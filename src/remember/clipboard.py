"""Cópia para a área de transferência da sessão gráfica."""

from __future__ import annotations

import os
import subprocess

from . import RememberError


def copy(text: str) -> None:
    cmd = ["wl-copy"] if os.environ.get("WAYLAND_DISPLAY") else ["xclip", "-selection", "clipboard"]
    try:
        # stdout/stderr soltos: o processo fica vivo em segundo plano servindo o conteúdo.
        subprocess.run(
            cmd, input=text.encode(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3, check=True
        )
    except FileNotFoundError as exc:
        raise RememberError(f"Para copiar, instale {'wl-clipboard' if cmd[0] == 'wl-copy' else 'xclip'}.") from exc
    except subprocess.SubprocessError as exc:
        raise RememberError(f"{cmd[0]} não conseguiu copiar.") from exc
