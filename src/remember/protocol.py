"""JSON delimitado por linha sobre socket Unix privado."""

from __future__ import annotations

import json
import socket
from pathlib import Path
from typing import Any

from . import RememberError


class NotRunning(RememberError):
    def __init__(self) -> None:
        super().__init__("O remember não está rodando. Abra com: remember")


def encode(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")


def connect(path: Path) -> socket.socket:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.connect(str(path))
    except (FileNotFoundError, ConnectionRefusedError) as exc:
        sock.close()
        raise NotRunning from exc
    return sock


def is_running(path: Path) -> bool:
    try:
        connect(path).close()
    except NotRunning:
        return False
    return True


def request(path: Path, cmd: str, timeout: float | None = 5.0, **args: Any) -> dict[str, Any]:
    """Envia um comando e devolve a resposta; erro do motor vira RememberError."""
    with connect(path) as sock:
        sock.settimeout(timeout)
        try:
            sock.sendall(encode({"cmd": cmd, **args}))
            with sock.makefile("rb") as stream:
                line = stream.readline()
        except OSError as exc:
            raise RememberError(f"O remember não respondeu: {exc}") from exc
    if not line:
        raise RememberError("O remember encerrou sem responder.")
    resp = json.loads(line)
    if "error" in resp:
        raise RememberError(resp["error"])
    return resp
