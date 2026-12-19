"""Captura de áudio e estado do PipeWire.

O WirePlumber liga cada captura ao dispositivo padrão e a religa quando ele muda, sem
interromper o `pw-cat`. Aqui só observamos o grafo para saber o que está ligado de fato.
"""

from __future__ import annotations

import json
import subprocess
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import IO, Any

import numpy as np

from . import RememberError

SAMPLE_RATE = 16000
PACKET_SAMPLES = 1536  # 96 ms = 3 janelas do VAD
PACKET_S = PACKET_SAMPLES / SAMPLE_RATE
_RETRY_S = 1.0

CHANNELS = ("cliente", "voce")


def rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(samples))))


def node_name(app_name: str, channel: str) -> str:
    return f"{app_name}-{'mon' if channel == 'cliente' else 'mic'}"


def capture_command(channel: str, target: str, app_name: str) -> list[str]:
    props: dict[str, Any] = {
        "application.name": app_name,
        "node.name": node_name(app_name, channel),
        # Sem isto, uma mudança antiga no mixer desviaria a captura para sempre.
        "state.restore-target": False,
        "state.restore-props": False,
    }
    if channel == "cliente":
        props["stream.capture.sink"] = True
    if target != "auto":
        # Dispositivo fixado: espera por ele em vez de gravar outro no lugar.
        props |= {"node.dont-fallback": True, "node.linger": True}
    return [
        "pw-cat", "--record", "--raw", "--target", target, "-P", json.dumps(props),
        "--rate", str(SAMPLE_RATE), "--channels", "1", "--format", "s16",
        "--latency", str(PACKET_SAMPLES), "-",
    ]  # fmt: skip


class _Process:
    """Mantém um processo do PipeWire vivo em uma thread até `stop()`."""

    def __init__(self, name: str, cmd: list[str], on_exit: Callable[[str], None]) -> None:
        self._cmd = cmd
        self._on_exit = on_exit
        self._stopping = threading.Event()
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        with self._lock:
            self._stopping.set()
            if self._proc is not None:
                self._proc.terminate()
        self._thread.join()

    def _consume(self, stdout: IO[bytes]) -> None:
        raise NotImplementedError

    def _run(self) -> None:
        while True:
            with self._lock:
                if self._stopping.is_set():
                    return
                self._proc = subprocess.Popen(self._cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            with self._proc as proc:
                self._consume(proc.stdout)
                detail = proc.stderr.read().decode("utf-8", "replace").strip()
            if self._stopping.is_set():
                return
            # Só acontece se o próprio PipeWire reiniciar.
            self._on_exit(detail or f"{self._cmd[0]} encerrou")
            self._stopping.wait(_RETRY_S)


class Capture(_Process):
    """Entrega pacotes float32 mono de 96 ms de um canal."""

    def __init__(
        self,
        channel: str,
        target: str,
        app_name: str,
        on_packet: Callable[[str, np.ndarray], None],
        on_exit: Callable[[str, str], None],
    ) -> None:
        super().__init__(f"pw-{channel}", capture_command(channel, target, app_name), lambda d: on_exit(channel, d))
        self._channel = channel
        self._on_packet = on_packet

    def _consume(self, stdout: IO[bytes]) -> None:
        size = PACKET_SAMPLES * 2
        while len(data := stdout.read(size)) == size:
            self._on_packet(self._channel, np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0)


@dataclass(frozen=True)
class Device:
    name: str
    description: str
    is_sink: bool


@dataclass
class Graph:
    """Cópia local dos nós e links do PipeWire, atualizada por eventos do `pw-dump`."""

    nodes: dict[int, dict[str, Any]] = field(default_factory=dict)
    links: dict[int, tuple[int, int]] = field(default_factory=dict)  # id -> (origem, destino)
    defaults: dict[str, str] = field(default_factory=dict)

    def update(self, objs: list[dict[str, Any]]) -> None:
        for obj in objs:
            oid, kind, info = obj["id"], obj.get("type", ""), obj.get("info")
            if kind.endswith(":Metadata"):
                if obj["props"].get("metadata.name") == "default":
                    for entry in obj["metadata"]:
                        if entry["key"] in ("default.audio.sink", "default.audio.source"):
                            self.defaults[entry["key"]] = entry["value"]["name"]
                continue
            # O PipeWire reaproveita ids: o objeto anterior com este id deixou de existir.
            self.nodes.pop(oid, None)
            self.links.pop(oid, None)
            if info is None:
                continue
            if kind.endswith(":Node"):
                self.nodes[oid] = {**info["props"], "state": info["state"]}
            elif kind.endswith(":Link"):
                self.links[oid] = (info["output-node-id"], info["input-node-id"])

    def devices(self) -> list[Device]:
        return [d for props in self.nodes.values() if (d := _device(props))]

    def captured_by(self, capture_node: str) -> Device | None:
        """Dispositivo que está ligado agora ao nó de captura."""
        for source, dest in self.links.values():
            if self.nodes.get(dest, {}).get("node.name") == capture_node:
                return _device(self.nodes.get(source, {}))
        return None

    def screen_shared(self) -> bool:
        """Há vídeo sendo produzido que não vem de uma câmera?"""
        return any(
            props.get("media.class") in ("Video/Source", "Stream/Output/Video")
            and props["state"] == "running"
            and props.get("device.api") not in ("v4l2", "libcamera")
            and "api.v4l2.path" not in props
            for props in self.nodes.values()
        )


def _device(props: dict[str, Any]) -> Device | None:
    media_class = props.get("media.class", "")
    if not media_class.startswith(("Audio/Sink", "Audio/Source", "Audio/Duplex")):
        return None
    name = props["node.name"]
    return Device(name, props.get("node.description") or name, media_class.startswith("Audio/Sink"))


def iter_dumps(lines: Iterator[bytes]) -> Iterator[list[dict[str, Any]]]:
    """Separa o fluxo do `pw-dump --monitor` em listas JSON (colchetes na coluna 0)."""
    buf: list[bytes] = []
    for line in lines:
        buf.append(line)
        if line.rstrip() == b"]":
            yield json.loads(b"".join(buf))
            buf.clear()


class GraphMonitor(_Process):
    """Chama `on_change` com o grafo atualizado a cada evento do PipeWire."""

    def __init__(self, on_change: Callable[[Graph], None]) -> None:
        super().__init__("pw-graph", ["pw-dump", "--monitor", "--no-colors"], lambda _detail: on_change(Graph()))
        self._on_change = on_change

    def _consume(self, stdout: IO[bytes]) -> None:
        graph = Graph()
        for objs in iter_dumps(stdout):
            graph.update(objs)
            self._on_change(graph)


def snapshot() -> Graph:
    try:
        proc = subprocess.run(["pw-dump", "--no-colors"], capture_output=True, timeout=5, check=True)
    except FileNotFoundError as exc:
        raise RememberError("pw-dump não encontrado. Instale o pacote pipewire-bin.") from exc
    except subprocess.SubprocessError as exc:
        raise RememberError("O PipeWire não está respondendo.") from exc
    graph = Graph()
    graph.update(json.loads(proc.stdout))
    return graph
