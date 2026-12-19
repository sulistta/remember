"""Motor completo com áudio e reconhecedor falsos, pelo socket de verdade."""

import json
import queue
import time
from unittest import mock

import numpy as np
import pytest

from remember import RememberError, engine as engine_mod
from remember.audio import PACKET_SAMPLES, Device
from remember.config import Config
from remember.engine import Engine, is_echo
from remember.protocol import NotRunning, connect, encode, is_running, request
from remember.session import Utterance
from remember.transcriber import Speech

PACKET = np.full(PACKET_SAMPLES, 0.1, dtype=np.float32)


class FakeTranscriber:
    """Cada pacote vira uma fala pronta."""

    def __init__(self, _recognizer, _vad, on_speech):
        self.on_speech, self.count, self.paused = on_speech, 0, False

    def feed(self, speaker, samples, now):
        if samples[0] < 0:
            raise RuntimeError("explodiu")
        self.count += 1
        self.on_speech(Speech(speaker, f"fala {self.count}", now, now, final=True))

    def flush(self):
        self.on_speech(Speech("cliente", "última", time.time(), time.time(), final=True))

    def finish_stalled(self, now):
        pass

    def set_paused(self, paused):
        self.paused = paused

    set_muted = mock.Mock()


@pytest.fixture
def make_engine(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    (tmp_path / "data" / "remember").mkdir(parents=True)
    for name in ("Capture", "GraphMonitor", "snapshot", "load_recognizer"):
        monkeypatch.setattr(engine_mod, name, mock.Mock())
    monkeypatch.setattr(engine_mod, "Transcriber", FakeTranscriber)
    monkeypatch.setattr(engine_mod.Model, "missing", lambda self: [])
    started = []

    def make(**cfg):
        e = Engine(Config(sessions_dir=str(tmp_path / "sessions"), **cfg), tmp_path / "run" / "ctl.sock")
        e.start()
        e._devices = {"cliente": Device("s", "Fone", True), "voce": Device("m", "Mic", False)}
        started.append(e)
        return e

    yield make
    for e in started:
        e.request_stop()
        assert e._closed.wait(5)


def subscribe(engine):
    with connect(engine._sock_file) as sock:
        sock.settimeout(5)
        sock.sendall(encode({"cmd": "subscribe"}))
        with sock.makefile("rb") as lines:
            yield from map(json.loads, lines)


def test_subscriber_gets_every_utterance_exactly_once(make_engine):
    e = make_engine()
    e._on_packet("cliente", PACKET)
    events = subscribe(e)
    init = next(events)
    for _ in range(50):
        e._on_packet("cliente", PACKET)
    e.request_stop()
    seen = [u["seq"] for u in init["utterances"]]
    seen += [ev["utterance"]["seq"] for ev in events if ev["type"] == "final"]
    assert seen == list(range(1, 53))  # 51 falas + a que estava aberta no encerramento


def test_stop_replies_only_after_saving(make_engine):
    e = make_engine()
    e._on_packet("cliente", PACKET)
    summary = request(e._sock_file, "stop")["summary"]
    assert summary["utterances"] == 2
    with open(summary["path"], encoding="utf-8") as f:
        assert "última" in f.read()
    assert e._closed.wait(5)
    assert not is_running(e._sock_file)


def test_commands(make_engine):
    e = make_engine(title="x")
    assert request(e._sock_file, "pause", on=True)["state"]["paused"] is True
    assert e._transcriber.paused is True
    assert request(e._sock_file, "mute", on=True)["state"]["mic_muted"] is True
    e._on_speech(Speech("cliente", "antes", time.time(), time.time(), final=True))
    e._on_speech(Speech("voce", "ao vivo", time.time(), time.time(), final=False))
    text = request(e._sock_file, "transcript", seconds=60, speaker=None)["text"]
    assert "Cliente: antes" in text
    assert text.endswith("Você: ao vivo…")
    assert "ao vivo" not in request(e._sock_file, "transcript", seconds=60, speaker="cliente")["text"]


def test_bad_requests_do_not_affect_the_engine(make_engine):
    e = make_engine()
    for cmd, args in (("nada", {}), ("pause", {}), ("transcript", {"seconds": "x", "speaker": None})):
        with pytest.raises(RememberError):
            request(e._sock_file, cmd, **args)
    with connect(e._sock_file) as sock:
        sock.sendall(b"lixo\n")
    assert request(e._sock_file, "status")["state"]


def test_second_instance_is_refused_and_first_survives(make_engine, tmp_path):
    e = make_engine()
    with pytest.raises(RememberError, match="já está rodando"):
        Engine(Config(sessions_dir=str(tmp_path)), e._sock_file).start()
    assert is_running(e._sock_file)


def test_stale_socket_is_replaced(make_engine, tmp_path):
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "ctl.sock").touch()
    assert is_running(make_engine()._sock_file)


def test_internal_error_saves_and_reports(make_engine):
    e = make_engine()
    e._on_packet("cliente", PACKET)
    e._on_packet("cliente", -PACKET)
    with pytest.raises(RememberError, match="explodiu"):
        e.wait()
    assert "fala 1" in e._session.path.read_text(encoding="utf-8")


def test_mic_audio_is_dropped_while_there_is_no_mic(make_engine):
    e = make_engine()
    e._devices["voce"] = None
    e._on_packet("voce", PACKET)
    e.request_stop()
    assert [u.speaker for u in e._session.history if u.speaker == "voce"] == []


def test_problems_name_the_missing_device(make_engine):
    e = make_engine()
    e._started -= 10
    e._devices["voce"] = None
    e._last_packet["cliente"] = time.monotonic()
    assert e._problems() == ["Você: nenhum microfone conectado"]
    e._last_packet["cliente"] -= 10
    assert e._problems()[0] == "Cliente: Fone parou de enviar áudio"


def test_stuck_client_is_dropped_without_blocking(make_engine, monkeypatch):
    monkeypatch.setattr(engine_mod, "_MAX_PENDING_EVENTS", 5)
    e = make_engine()
    stuck = queue.Queue()
    e._subscribers.append(stuck)
    for _ in range(10):
        e._broadcast({"type": "x"})
    assert stuck not in e._subscribers


def test_request_without_engine(tmp_path):
    with pytest.raises(NotRunning):
        request(tmp_path / "nada.sock", "status")


def test_is_echo():
    client = [Utterance("cliente", "precisamos subir o deploy amanha cedo", 100.0, 104.0, 1)]
    assert is_echo("precisamos subir o deploy amanha sedo", 101.0, 104.5, client)
    assert not is_echo("beleza combinado", 101.0, 102.5, client)
    assert not is_echo("precisamos subir o deploy amanha cedo", 120.0, 123.0, client)
