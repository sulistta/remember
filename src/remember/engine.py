"""Motor: captura dos dois canais -> transcrição -> sessão, servido por um socket local.

A TUI e a CLI são sempre clientes do socket, com o motor no mesmo processo (`remember`)
ou em segundo plano (`remember start`).
"""

from __future__ import annotations

import difflib
import fcntl
import json
import os
import queue
import signal
import socket
import sys
import threading
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from . import RememberError
from .audio import CHANNELS, PACKET_S, Capture, Device, Graph, GraphMonitor, node_name, rms, snapshot
from .config import Config, log_path, private_dir, socket_path
from .models import Model
from .protocol import encode
from .session import SPEAKERS, SessionStore, Utterance, format_transcript, since
from .transcriber import Speech, Transcriber, load_recognizer, load_vad

_TICK_S = 0.2
_NO_SIGNAL_S = 2.0
_LAG_WARN_S = 3.0
_ECHO_WARN_S = 12.0
_MAX_BACKLOG = int(len(CHANNELS) * 120 / PACKET_S)  # 2 minutos de atraso
_MAX_PENDING_EVENTS = 5000
_SEND_TIMEOUT_S = 5.0


@dataclass(frozen=True)
class Summary:
    path: str  # vazio se não houve o que salvar
    utterances: int
    duration_s: float
    write_error: str


def is_echo(text: str, start: float, end: float, client: list[Utterance]) -> bool:
    """A fala do microfone repete o que saiu na caixa de som?"""
    if len(text) < 10:
        return False
    for other in client:
        if other.end < start - 2.0 or other.start > end + 2.0 or len(other.text) < 10:
            continue
        if text in other.text or other.text in text:
            return True
        if difflib.SequenceMatcher(None, text, other.text).ratio() >= 0.82:
            return True
    return False


class Engine:
    def __init__(self, cfg: Config, sock_file: Path | None = None) -> None:
        self.cfg = cfg
        self._sock_file = sock_file or socket_path()
        self._stop = threading.Event()
        self._closed = threading.Event()  # só depois de salvar e avisar os clientes
        self._audio: queue.Queue[tuple[str, np.ndarray, float] | None] = queue.Queue(_MAX_BACKLOG)

        # Protege tudo abaixo. Nunca chame o transcritor segurando este lock.
        self._lock = threading.RLock()
        self._live: dict[str, Utterance] = {}
        self._subscribers: list[queue.Queue[bytes | None]] = []
        self._levels = dict.fromkeys(CHANNELS, 0.0)
        self._last_packet = dict.fromkeys(CHANNELS, 0.0)
        self._devices: dict[str, Device | None] = dict.fromkeys(CHANNELS)
        self._capture_errors: dict[str, str] = {}
        self._screen_shared = False
        self._paused = False
        self._mic_muted = False
        self._lag_s = 0.0
        self._lost_packets = 0
        self._echo_until = 0.0
        self._crash = ""
        self._last_state: dict[str, Any] = {}

    # --- ciclo de vida -------------------------------------------------------------------

    def start(self) -> None:
        """Sobe tudo ou levanta RememberError. Ao retornar, já está transcrevendo."""
        model = Model(Path(self.cfg.model_dir).expanduser(), self.cfg.chunk_ms)
        if model.missing():
            raise RememberError("Modelo não encontrado. Baixe uma vez com: remember download-model")
        self._acquire_instance()
        snapshot()  # falha já, e com mensagem clara, se não houver PipeWire
        recognizer = load_recognizer(model, self.cfg.num_threads)
        self._transcriber = Transcriber(recognizer, load_vad, self._on_speech)
        self._session = SessionStore(Path(self.cfg.sessions_dir).expanduser(), self.cfg.title, self.cfg.ephemeral)

        self._sock_file.unlink(missing_ok=True)  # com a trava na mão, um socket antigo é só resto
        self._server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._server.bind(str(self._sock_file))
        self._sock_file.chmod(0o600)
        self._server.listen()

        targets = {"cliente": self.cfg.sink, "voce": self.cfg.source}
        self._captures = [
            Capture(ch, targets[ch], self.cfg.pipewire_app_name, self._on_packet, self._on_capture_exit)
            for ch in CHANNELS
        ]
        self._graph = GraphMonitor(self._on_graph)
        self._started = time.monotonic()
        threading.excepthook = self._on_thread_crash
        self._asr = threading.Thread(target=self._transcribe, name="asr", daemon=True)
        self._asr.start()
        for worker in (self._graph, *self._captures):
            worker.start()
        threading.Thread(target=self._accept, name="ipc", daemon=True).start()
        threading.Thread(target=self._supervise, name="engine", daemon=True).start()

    def request_stop(self) -> None:
        self._stop.set()

    def wait(self) -> Summary:
        """Espera o encerramento completo, com a sessão já salva."""
        self._closed.wait()
        if self._crash:
            raise RememberError(f"{self._crash}\n{self._describe_saved()}")
        return self.summary()

    def summary(self) -> Summary:
        s = self._session
        return Summary(
            str(s.path) if s.path and s.history else "", len(s.history), time.time() - s.started_at, s.write_error
        )

    @property
    def transcript(self) -> str:
        return format_transcript(self._session.history)

    def _describe_saved(self) -> str:
        s = self.summary()
        return f"A transcrição até aqui está em: {s.path}" if s.path and not s.write_error else self.transcript

    def _acquire_instance(self) -> None:
        private_dir(self._sock_file.parent)
        self._instance: TextIO = open(self._sock_file.with_suffix(".lock"), "w")
        try:
            fcntl.flock(self._instance, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self._instance.close()
            raise RememberError("O remember já está rodando.") from exc

    def _on_thread_crash(self, args: threading.ExceptHookArgs) -> None:
        """Um erro inesperado encerra e salva, em vez de seguir transcrevendo pela metade."""
        with open(log_path(), "a", encoding="utf-8") as log:
            traceback.print_exception(args.exc_type, args.exc_value, args.exc_traceback, file=log)
        self._crash = f"Erro interno: {args.exc_value!r} (detalhes em {log_path()})"
        self._stop.set()

    def _supervise(self) -> None:
        while not self._stop.wait(_TICK_S):
            self._tick()
        try:
            self._shutdown()
        finally:
            self._closed.set()

    def _shutdown(self) -> None:
        for worker in (*self._captures, self._graph):
            worker.stop()
        if self._asr.is_alive():
            self._audio.put(None)  # transcreve tudo que já foi capturado antes de fechar
            self._asr.join()
            self._transcriber.flush()
        with self._lock:
            self._session.close()
            self._broadcast({"type": "shutdown"})
            subscribers, self._subscribers = self._subscribers, []
            for events in subscribers:
                events.put(None)
        self._sock_file.unlink(missing_ok=True)
        self._server.shutdown(socket.SHUT_RDWR)  # acorda o accept()
        self._server.close()
        self._instance.close()
        threading.excepthook = threading.__excepthook__

    # --- áudio ---------------------------------------------------------------------------

    def _on_packet(self, channel: str, samples: np.ndarray) -> None:
        with self._lock:
            self._capture_errors.pop(channel, None)
            self._last_packet[channel] = time.monotonic()
            if self._devices[channel] is None:
                return
            self._levels[channel] = max(self._levels[channel], rms(samples))
        try:
            self._audio.put_nowait((channel, samples, time.time()))
        except queue.Full:
            with self._lock:
                self._lost_packets += 1

    def _on_capture_exit(self, channel: str, detail: str) -> None:
        with self._lock:
            self._capture_errors[channel] = detail

    def _on_graph(self, graph: Graph) -> None:
        with self._lock:
            for ch in CHANNELS:
                device = graph.captured_by(node_name(self.cfg.pipewire_app_name, ch))
                if ch == "voce" and device and device.is_sink:
                    device = None  # sem microfone, o PipeWire liga este canal ao áudio do cliente
                self._devices[ch] = device
            self._screen_shared = graph.screen_shared()

    def _transcribe(self) -> None:
        while True:
            try:
                item = self._audio.get(timeout=1.0)
            except queue.Empty:
                self._transcriber.finish_stalled(time.time())
                continue
            if item is None:
                return
            channel, samples, captured_at = item
            self._transcriber.feed(channel, samples, captured_at)
            now = time.time()
            self._lag_s = now - captured_at
            if self._audio.empty():
                self._transcriber.finish_stalled(now)

    def _on_speech(self, speech: Speech) -> None:
        with self._lock:
            if speech.final:
                if speech.speaker == "voce":
                    client = since(self._session.history, 15.0, speech.end)
                    client += self._live.values()  # o eco costuma terminar antes da fala original
                    client = [u for u in client if u.speaker == "cliente"]
                    if is_echo(speech.text, speech.start, speech.end, client):
                        self._echo_until = time.monotonic() + _ECHO_WARN_S
                item = self._session.add(speech.speaker, speech.text, speech.start, speech.end)
                self._broadcast({"type": "final", "utterance": item.to_dict()})
                return
            if speech.text:
                item = Utterance(speech.speaker, speech.text, speech.start, speech.end)
                self._live[speech.speaker] = item
            else:
                self._live.pop(speech.speaker, None)
            self._broadcast({"type": "live", "utterances": self._live_dicts()})

    def _live_dicts(self) -> list[dict[str, Any]]:
        return [u.to_dict() for u in sorted(self._live.values(), key=lambda u: u.sort_key)]

    # --- estado --------------------------------------------------------------------------

    def _tick(self) -> None:
        with self._lock:
            levels, self._levels = self._levels, dict.fromkeys(CHANNELS, 0.0)
            state = self._state()
            if state != self._last_state:
                self._last_state = state
                self._broadcast({"type": "state", "state": state})
            self._broadcast({"type": "levels", "levels": levels}, lossy=True)

    def _state(self) -> dict[str, Any]:
        s = self._session
        return {
            "paused": self._paused,
            "mic_muted": self._mic_muted,
            "screen_shared": self._screen_shared,
            "devices": {ch: d.description if d else "" for ch, d in self._devices.items()},
            "problems": self._problems(),
            "title": s.title,
            "started_at": s.started_at,
            "ephemeral": self.cfg.ephemeral,
            "session_file": str(s.path or ""),
            "utterances": len(s.history),
        }

    def _problems(self) -> list[str]:
        now = time.monotonic()
        problems = []
        for ch, missing in (
            ("cliente", "nenhuma saída de áudio conectada"),
            ("voce", "nenhum microfone conectado"),
        ):
            device = self._devices[ch]
            if now - self._started < _NO_SIGNAL_S:
                continue
            if error := self._capture_errors.get(ch):
                problems.append(f"{SPEAKERS[ch]}: captura interrompida, reconectando ({error})")
            elif device is None:
                problems.append(f"{SPEAKERS[ch]}: {missing}")
            elif now - self._last_packet[ch] > _NO_SIGNAL_S:
                problems.append(f"{SPEAKERS[ch]}: {device.description} parou de enviar áudio")
        if self._session.write_error:
            problems.append(self._session.write_error)
        if self._lost_packets:
            problems.append(f"{self._lost_packets * PACKET_S:.0f}s de áudio perdidos: CPU sobrecarregada")
        elif self._lag_s > _LAG_WARN_S:
            problems.append("transcrição atrasada: CPU sobrecarregada")
        if now < self._echo_until:
            problems.append("seu microfone está captando o cliente: use fone")
        return problems

    # --- socket --------------------------------------------------------------------------

    def _broadcast(self, event: dict[str, Any], lossy: bool = False) -> None:
        with self._lock:
            data = encode(event) if self._subscribers else b""
            for events in list(self._subscribers):
                if lossy and not events.empty():
                    continue
                if events.qsize() >= _MAX_PENDING_EVENTS:  # cliente travado: não pode segurar o motor
                    self._subscribers.remove(events)
                    events.put(None)
                else:
                    events.put(data)

    def _accept(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._server.accept()
            except OSError:
                return  # socket fechado no encerramento
            # Não-daemon: a última resposta (`stop`) precisa sair antes de o processo terminar.
            threading.Thread(target=self._serve, args=(conn,), name="ipc-client", daemon=False).start()

    def _serve(self, conn: socket.socket) -> None:
        with conn:
            conn.settimeout(_SEND_TIMEOUT_S)
            try:
                with conn.makefile("rb") as stream:
                    line = stream.readline()
                if not line:
                    return
                req = json.loads(line)
                if req["cmd"] == "subscribe":
                    self._stream_events(conn)
                    return
                try:
                    resp = self._handle(req)
                except (KeyError, TypeError) as exc:
                    resp = {"error": f"Pedido inválido: {exc!r}"}
                conn.sendall(encode(resp))
            except (OSError, ValueError):
                return  # o cliente foi embora ou não fala o nosso protocolo

    def _stream_events(self, conn: socket.socket) -> None:
        events: queue.Queue[bytes | None] = queue.Queue()
        with self._lock:  # nenhuma fala cai entre o retrato inicial e a inscrição
            init = {
                "type": "init",
                "state": self._state(),
                "utterances": [u.to_dict() for u in self._session.history],
                "live": self._live_dicts(),
            }
            self._subscribers.append(events)
        try:
            conn.sendall(encode(init))
            while (data := events.get()) is not None:
                conn.sendall(data)
        finally:
            with self._lock:
                if events in self._subscribers:
                    self._subscribers.remove(events)

    def _handle(self, req: dict[str, Any]) -> dict[str, Any]:
        match req["cmd"]:
            case "status":
                pass
            case "pause":
                self._transcriber.set_paused(req["on"])
                self._paused = req["on"]
                self._tick()
            case "mute":
                self._transcriber.set_muted("voce", req["on"])
                self._mic_muted = req["on"]
                self._tick()
            case "transcript":
                with self._lock:
                    live = sorted(self._live.values(), key=lambda u: u.sort_key)
                    items = since([*self._session.history, *live], req["seconds"])
                return {"text": format_transcript([u for u in items if req["speaker"] in (None, u.speaker)])}
            case "stop":
                self._stop.set()
                self._closed.wait()
                return {"summary": asdict(self.summary())}
            case other:
                return {"error": f"Comando desconhecido: {other}"}
        with self._lock:
            return {"state": self._state()}


def main() -> None:
    """Processo em segundo plano: lê a configuração no stdin e avisa no stdout quando estiver pronto."""
    engine = Engine(Config(**json.load(sys.stdin)))
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, lambda *_: engine.request_stop())
    try:
        engine.start()
    except (RememberError, OSError) as exc:
        print(json.dumps({"error": str(exc)}), flush=True)
        raise SystemExit(1) from exc
    print(json.dumps({"pid": os.getpid()}), flush=True)
    os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    engine.wait()


if __name__ == "__main__":
    main()
