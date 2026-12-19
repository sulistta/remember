"""Áudio de dois canais -> falas, com um único reconhecedor sherpa-onnx em streaming.

A decodificação é greedy: tokens só são acrescentados, nunca revistos. Por isso uma palavra
está pronta assim que a próxima começa, e pode ir para o histórico sem reiniciar o stream.
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import sherpa_onnx

from .audio import CHANNELS, PACKET_S, SAMPLE_RATE
from .models import VAD_MODEL, Model

_VAD_WINDOW = 512
_PRE_ROLL = 4  # pacotes guardados antes da voz ser detectada, para não perder o ataque
_END_SILENCE_S = 1.15  # silêncio que encerra a fala
_IDLE_TEXT_S = 1.5  # sem palavra nova por este tempo: a frase acabou, mesmo com barulho
_MAX_OPEN_S = 12.0  # falas longas vão para o disco em partes
_STALL_S = 2.0  # canal que parou de mandar áudio
_FLUSH = np.zeros(int(SAMPLE_RATE * 0.8), dtype=np.float32)  # empurra as últimas palavras


@dataclass(frozen=True)
class Speech:
    """Trecho de fala. `final` vai para o histórico; senão é o texto ao vivo do canal."""

    speaker: str
    text: str
    start: float
    end: float
    final: bool


@dataclass
class Word:
    text: str
    start: float


@dataclass
class _Channel:
    vad: Any
    muted: bool = False
    last_packet: float = 0.0
    pre_roll: deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=_PRE_ROLL))
    stream: Any = None  # None = em silêncio
    origin: float = 0.0  # horário real do início do stream
    fed_s: float = 0.0
    silent_s: float = 0.0
    since_word_s: float = 0.0
    tokens_seen: int = 0
    words: list[Word] = field(default_factory=list)  # reconhecidas e ainda não finalizadas
    cuts: list[float] = field(default_factory=list)  # quando o outro lado começou a falar
    shown: str = ""  # último texto ao vivo emitido

    def close(self) -> None:
        # Stream novo a cada fala: o contexto da anterior prejudica interjeições curtas.
        self.stream = None
        self.fed_s = self.silent_s = self.since_word_s = 0.0
        self.tokens_seen = 0
        self.words.clear()
        self.cuts.clear()


def load_recognizer(model: Model, num_threads: int) -> Any:
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(model.tokens),
        encoder=str(model.part("encoder")),
        decoder=str(model.part("decoder")),
        joiner=str(model.part("joiner")),
        num_threads=num_threads,
        sample_rate=SAMPLE_RATE,
        decoding_method="greedy_search",
    )


def load_vad() -> Any:
    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = str(VAD_MODEL)
    cfg.silero_vad.threshold = 0.3  # abaixo do padrão (0,5): perder fala é pior que decodificar à toa
    cfg.silero_vad.min_speech_duration = 0.05
    cfg.silero_vad.min_silence_duration = 0.1
    cfg.silero_vad.window_size = _VAD_WINDOW
    cfg.sample_rate = SAMPLE_RATE
    return sherpa_onnx.VadModel.create(cfg)


class Transcriber:
    """Recebe pacotes de `PACKET_SAMPLES` amostras. `on_speech` é chamado em ordem, sob o lock."""

    def __init__(self, recognizer: Any, vad_factory: Callable[[], Any], on_speech: Callable[[Speech], None]) -> None:
        self._recognizer = recognizer
        self._on_speech = on_speech
        self._lock = threading.Lock()
        self._paused = False
        self._channels = {spk: _Channel(vad_factory()) for spk in CHANNELS}

    def feed(self, speaker: str, samples: np.ndarray, now: float) -> None:
        """`now` é o horário de captura do fim do pacote."""
        with self._lock:
            ch = self._channels[speaker]
            ch.last_packet = now
            if self._paused or ch.muted:
                return
            voiced = False
            for i in range(0, len(samples), _VAD_WINDOW):
                voiced |= ch.vad.is_speech(samples[i : i + _VAD_WINDOW])
            if ch.stream is None:
                ch.pre_roll.append(samples)
                if not voiced:
                    return
                ch.stream = self._recognizer.create_stream()
                samples = np.concatenate(ch.pre_roll)
                ch.pre_roll.clear()
            ch.silent_s = 0.0 if voiced else ch.silent_s + PACKET_S
            ch.fed_s += len(samples) / SAMPLE_RATE
            if abs(now - ch.fed_s - ch.origin) > 1.0:
                ch.origin = now - ch.fed_s  # início da fala, ou a captura ficou um tempo sem áudio
            if ch.silent_s >= _END_SILENCE_S:
                self._decode(speaker, samples)
                self._finish(speaker, now - ch.silent_s)
                return
            ch.since_word_s += len(samples) / SAMPLE_RATE
            self._decode(speaker, samples)
            self._split_at_cuts(speaker)
            if ch.words and ch.since_word_s >= _IDLE_TEXT_S:
                self._commit(speaker, len(ch.words), now - ch.since_word_s)
            elif ch.words and now - ch.words[0].start >= _MAX_OPEN_S:
                self._commit_long(speaker)
            self._show(speaker, now)

    def _decode(self, speaker: str, samples: np.ndarray) -> None:
        ch = self._channels[speaker]
        ch.stream.accept_waveform(SAMPLE_RATE, samples)
        decoded = False
        while self._recognizer.is_ready(ch.stream):
            self._recognizer.decode_stream(ch.stream)
            decoded = True
        if not decoded:
            return
        tokens = self._recognizer.tokens(ch.stream)
        if len(tokens) == ch.tokens_seen:
            return
        times = self._recognizer.timestamps(ch.stream)
        had_words = bool(ch.words)
        for token, t in zip(tokens[ch.tokens_seen :], times[ch.tokens_seen :], strict=True):
            if ch.words and not token.startswith(" "):
                ch.words[-1].text += token
            else:
                ch.words.append(Word(token.strip(), ch.origin + t))
        ch.tokens_seen = len(tokens)
        ch.since_word_s = 0.0
        if not had_words:
            for spk, other in self._channels.items():
                if spk != speaker and other.words:
                    other.cuts.append(ch.words[0].start)

    def _split_at_cuts(self, speaker: str) -> None:
        """Separa o que foi dito antes de o outro lado falar, para o histórico ficar em ordem."""
        ch = self._channels[speaker]
        # Espera surgir uma palavra depois do corte: a última ainda pode estar incompleta.
        while ch.cuts and ch.words and ch.words[-1].start >= ch.cuts[0]:
            at = ch.cuts.pop(0)
            self._commit(speaker, sum(w.start < at for w in ch.words), at)

    def _commit_long(self, speaker: str) -> None:
        """Finaliza parte de uma fala longa, cortando na maior pausa da segunda metade."""
        words = self._channels[speaker].words
        if len(words) < 2:
            return
        first = max(1, len(words) // 2)
        cut = max(range(first, len(words)), key=lambda i: words[i].start - words[i - 1].start)
        self._commit(speaker, cut, words[cut].start)

    def _commit(self, speaker: str, count: int, end: float) -> None:
        ch = self._channels[speaker]
        done, ch.words = ch.words[:count], ch.words[count:]
        if not ch.words:
            ch.cuts.clear()
        if done:
            start = done[0].start
            text = " ".join(w.text for w in done)
            self._on_speech(Speech(speaker, text, start, max(start, end), final=True))

    def _show(self, speaker: str, now: float) -> None:
        ch = self._channels[speaker]
        text = " ".join(w.text for w in ch.words)
        if text != ch.shown:
            ch.shown = text
            start = ch.words[0].start if ch.words else now
            self._on_speech(Speech(speaker, text, start, max(start, now), final=False))

    def _finish(self, speaker: str, end: float) -> None:
        ch = self._channels[speaker]
        if ch.stream is None:
            return
        self._decode(speaker, _FLUSH)
        self._split_at_cuts(speaker)
        self._commit(speaker, len(ch.words), end)
        ch.close()
        self._show(speaker, end)

    def _discard(self, speaker: str) -> None:
        ch = self._channels[speaker]
        ch.close()
        ch.pre_roll.clear()
        self._show(speaker, ch.last_packet)

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self._paused = paused
            if paused:
                for speaker in self._channels:
                    self._discard(speaker)

    def set_muted(self, speaker: str, muted: bool) -> None:
        with self._lock:
            self._channels[speaker].muted = muted
            if muted:
                self._discard(speaker)

    def finish_stalled(self, now: float) -> None:
        """Encerra a fala de um canal que parou de mandar áudio (dispositivo removido)."""
        with self._lock:
            for speaker, ch in self._channels.items():
                if now - ch.last_packet > _STALL_S:
                    self._finish(speaker, ch.last_packet)

    def flush(self) -> None:
        with self._lock:
            for speaker, ch in self._channels.items():
                self._finish(speaker, ch.last_packet)
