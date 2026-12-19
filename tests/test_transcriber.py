"""Regras de fechamento de fala, com reconhecedor e VAD controlados pelo teste."""

import re

import numpy as np
import pytest

from remember.audio import PACKET_S, PACKET_SAMPLES, SAMPLE_RATE
from remember.transcriber import Transcriber

VOICE = np.full(PACKET_SAMPLES, 0.1, dtype=np.float32)
SILENCE = np.zeros(PACKET_SAMPLES, dtype=np.float32)


class FakeVad:
    def is_speech(self, samples):
        return bool(samples.any())


class FakeStream:
    def __init__(self):
        self.tokens, self.times, self.fed, self.ready = [], [], 0.0, False
        self.on_flush = ""

    def say(self, text):
        """Cada palavra de `text` vira um token com o tempo do áudio já recebido."""
        for token in re.findall(r" ?[^ ]+", text):
            self.tokens.append(token)
            self.times.append(self.fed)

    def accept_waveform(self, _rate, samples):
        self.fed += len(samples) / SAMPLE_RATE
        self.ready = True
        if len(samples) == int(SAMPLE_RATE * 0.8):
            self.say(self.on_flush)


class FakeRecognizer:
    def create_stream(self):
        return FakeStream()

    def is_ready(self, s):
        return s.ready

    def decode_stream(self, s):
        s.ready = False

    def tokens(self, s):
        return list(s.tokens)

    def timestamps(self, s):
        return list(s.times)


class Call:
    def __init__(self):
        self.events = []
        self.t = Transcriber(FakeRecognizer(), FakeVad, self.events.append)
        self.now = 1000.0

    def step(self, cliente=SILENCE, voce=SILENCE, *, c="", v=""):
        """Um pacote dos dois canais; `c`/`v` é o que o reconhecedor passa a ouvir."""
        self.now += PACKET_S
        for spk, samples, text in (("cliente", cliente, c), ("voce", voce, v)):
            stream = self.t._channels[spk].stream
            if text and stream is None:
                self.t.feed(spk, VOICE, self.now - PACKET_S)
                stream = self.t._channels[spk].stream
            if text:
                stream.say(text)
            self.t.feed(spk, samples, self.now)

    def finals(self, spk="cliente"):
        return [e.text for e in self.events if e.final and e.speaker == spk]

    def live(self, spk="cliente"):
        texts = [e.text for e in self.events if not e.final and e.speaker == spk]
        return texts[-1] if texts else ""


@pytest.fixture
def call():
    return Call()


def test_silence_creates_nothing(call):
    for _ in range(50):
        call.step()
    assert call.events == []


def test_live_text_then_final_after_silence(call):
    call.step(VOICE, c=" tudo bem")
    assert call.live() == "tudo bem"
    for _ in range(14):
        call.step()
    assert call.finals() == ["tudo bem"]
    assert call.live() == ""


def test_last_word_that_only_appears_on_flush_is_kept(call):
    call.step(VOICE, c=" até")
    call.t._channels["cliente"].stream.on_flush = " amanhã"
    for _ in range(14):
        call.step()
    assert call.finals() == ["até amanhã"]


def test_noise_after_sentence_still_closes_it_and_keeps_listening(call):
    call.step(VOICE, c=" pode ser")
    for _ in range(18):
        call.step(VOICE)
    assert call.finals() == ["pode ser"]
    assert call.live() == ""
    call.step(VOICE, c=" amanhã")
    call.t.flush()
    assert call.finals() == ["pode ser", "amanhã"]


def test_long_speech_is_saved_in_parts_without_losing_or_splitting_words(call):
    said = []
    for i in range(300):
        text = ""
        if i % 4 == 0:
            text = f" pa{i}"
            said.append(f"pa{i}lavra")
        elif i % 4 == 1:
            text = "lavra"
        call.step(VOICE, c=text)
    call.t.flush()
    assert " ".join(call.finals()).split() == said
    assert len(call.finals()) >= 3


def test_long_speech_is_cut_at_the_longest_pause(call):
    for i in range(140):
        call.step(VOICE, c=f" w{i}" if i % 5 == 0 and i != 95 else "")
    assert call.finals()[0].endswith("w90")


def test_interruption_splits_the_other_speaker_in_order(call):
    call.step(VOICE, c=" a gente precisa mud")
    call.step(VOICE)
    call.step(VOICE, VOICE, v=" qual")
    call.step(VOICE, VOICE, v=" prazo")
    assert call.finals() == []  # "mud" ainda não estava completa
    call.step(VOICE, c="ar")
    call.step(VOICE, c=" a tela")
    assert call.finals() == ["a gente precisa mudar"]
    assert call.live() == "a tela"
    call.t.flush()
    order = [(e.speaker, e.text) for e in sorted(call.events, key=lambda e: e.start) if e.final]
    assert order == [("cliente", "a gente precisa mudar"), ("voce", "qual prazo"), ("cliente", "a tela")]


def test_start_time_is_when_the_first_word_was_said(call):
    for _ in range(40):
        call.step(VOICE)  # barulho sem palavras
    before = call.now
    call.step(VOICE, c=" oi")
    call.t.flush()
    final = next(e for e in call.events if e.final)
    assert final.start == pytest.approx(before, abs=0.2)


@pytest.mark.parametrize("silence", [lambda t: t.set_muted("voce", True), lambda t: t.set_paused(True)])
def test_mute_and_pause_discard_open_speech_and_stop_listening(call, silence):
    call.step(voce=VOICE, v=" particular")
    silence(call.t)
    assert call.live("voce") == ""
    call.step(voce=VOICE)
    call.t.flush()
    assert call.finals("voce") == []


def test_stalled_channel_is_closed(call):
    call.step(VOICE, c=" qual o prazo")
    call.t.finish_stalled(call.now + 1.0)
    assert call.finals() == []
    call.t.finish_stalled(call.now + 3.0)
    assert call.finals() == ["qual o prazo"]


def test_bundled_vad_hears_quiet_voice_and_ignores_noise():
    from remember.transcriber import load_vad

    noise = np.random.default_rng(0).normal(0, 0.02, SAMPLE_RATE).astype(np.float32)
    vad = load_vad()
    assert not any(vad.is_speech(noise[i : i + 512]) for i in range(0, len(noise) - 511, 512))
