"""Configuração e caminhos XDG privados."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, fields
from pathlib import Path

from . import RememberError
from .models import CHUNKS_MS

APP_NAME = "remember"


def data_dir() -> Path:
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / APP_NAME


def config_path() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / APP_NAME / "config.json"


def runtime_dir() -> Path:
    base = os.environ.get("XDG_RUNTIME_DIR")
    if not base:
        raise RememberError("XDG_RUNTIME_DIR não definido: rode o remember dentro da sua sessão de usuário.")
    return Path(base) / APP_NAME


def socket_path() -> Path:
    return runtime_dir() / "ctl.sock"


def log_path() -> Path:
    return data_dir() / "engine.log"


def private_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    path.chmod(0o700)
    return path


@dataclass(frozen=True)
class Config:
    sink: str = "auto"  # node.name do PipeWire, ou "auto" para seguir o padrão do sistema
    source: str = "auto"
    chunk_ms: int = 320
    num_threads: int = 1  # 2+ threads gastam ~3x mais CPU sem reduzir a latência deste modelo
    pipewire_app_name: str = "audio-capture"
    model_dir: str = field(default_factory=lambda: str(data_dir() / "models" / "zipformer-pt-telefonia"))
    sessions_dir: str = field(default_factory=lambda: str(data_dir() / "sessions"))
    title: str = ""
    ephemeral: bool = False

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if type(value).__name__ != f.type:
                raise RememberError(f"Configuração inválida: '{f.name}' deve ser {f.type}, não {value!r}.")
        if self.chunk_ms not in CHUNKS_MS:
            raise RememberError(f"Configuração inválida: chunk_ms deve ser um de {CHUNKS_MS}.")
        if self.num_threads < 1:
            raise RememberError("Configuração inválida: num_threads deve ser 1 ou mais.")


def load_config() -> Config:
    path = config_path()
    if not path.exists():
        return Config()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RememberError(f"Não foi possível ler {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise RememberError(f"{path} precisa conter um objeto JSON.")
    unknown = sorted(raw.keys() - {f.name for f in fields(Config)})
    if unknown:
        raise RememberError(f"Opção desconhecida em {path}: {', '.join(unknown)}")
    return Config(**raw)
