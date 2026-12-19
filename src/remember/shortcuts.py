"""Atalho global do GNOME (funciona no Wayland) para copiar os últimos 60 segundos."""

from __future__ import annotations

import ast
import subprocess
from pathlib import Path

from . import RememberError

BINDING = "Super+Alt+C"
_SCHEMA = "org.gnome.settings-daemon.plugins.media-keys"
_PATH = "/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/remember-copy/"
_LAUNCHER = Path(__file__).resolve().parents[2] / "bin" / "remember"


def _gsettings(*args: str) -> str:
    try:
        return subprocess.run(["gsettings", *args], capture_output=True, text=True, check=True).stdout.strip()
    except FileNotFoundError as exc:
        raise RememberError("Os atalhos globais dependem do GNOME (gsettings não encontrado).") from exc
    except subprocess.CalledProcessError as exc:
        raise RememberError(f"O GNOME recusou a configuração: {exc.stderr.strip()}") from exc


def _registered() -> list[str]:
    return ast.literal_eval(_gsettings("get", _SCHEMA, "custom-keybindings").removeprefix("@as "))


def install() -> None:
    if not _LAUNCHER.is_file():
        raise RememberError(f"Lançador não encontrado em {_LAUNCHER}.")
    entry = f"{_SCHEMA}.custom-keybinding:{_PATH}"
    _gsettings("set", entry, "name", "Remember: copiar últimos 60s")
    _gsettings("set", entry, "command", f"'{_LAUNCHER}' copy")
    _gsettings("set", entry, "binding", "<Super><Alt>c")
    paths = _registered()
    if _PATH not in paths:
        _gsettings("set", _SCHEMA, "custom-keybindings", str([*paths, _PATH]))


def uninstall() -> None:
    paths = _registered()
    if _PATH in paths:
        _gsettings("set", _SCHEMA, "custom-keybindings", str([p for p in paths if p != _PATH]))
        _gsettings("reset-recursively", f"{_SCHEMA}.custom-keybinding:{_PATH}")
