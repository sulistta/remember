"""Falas da sessão: histórico em memória e Markdown privado sempre em ordem cronológica."""

from __future__ import annotations

import os
import re
import time
from bisect import insort
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import private_dir

SPEAKERS = {"cliente": "Cliente", "voce": "Você"}


@dataclass(frozen=True)
class Utterance:
    speaker: str  # "cliente" | "voce"
    text: str
    start: float
    end: float
    seq: int = 0  # 0 = texto ao vivo, ainda mudando

    @property
    def sort_key(self) -> tuple[float, float, int]:
        return self.start, self.end, self.seq

    @property
    def clock(self) -> str:
        return format_clock(self.start)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def format_clock(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%H:%M:%S")


def format_duration(seconds: float) -> str:
    mins, secs = divmod(max(0, int(seconds)), 60)
    hours, mins = divmod(mins, 60)
    return f"{hours}:{mins:02d}:{secs:02d}" if hours else f"{mins}:{secs:02d}"


def format_transcript(items: list[Utterance]) -> str:
    return "\n".join(f"[{u.clock}] {SPEAKERS[u.speaker]}: {u.text}{'' if u.seq else '…'}" for u in items)


def since(items: list[Utterance], seconds: float, now: float | None = None) -> list[Utterance]:
    """Falas que terminaram nos últimos `seconds` segundos (0 = todas)."""
    if seconds <= 0:
        return list(items)
    cutoff = (time.time() if now is None else now) - seconds
    return [u for u in items if u.end >= cutoff]


def slugify(title: str) -> str:
    return re.sub(r"[^\w-]+", "-", title.lower()).strip("-_")[:40].strip("-_")


class SessionStore:
    """Grava cada fala assim que termina. O arquivo só passa a existir na primeira fala."""

    def __init__(self, sessions_dir: Path, title: str = "", ephemeral: bool = False, started_at: float | None = None):
        self.started_at = time.time() if started_at is None else started_at
        self.title = title.strip()
        self.history: list[Utterance] = []
        self.write_error = ""
        self.path: Path | None = None
        self._ended_at: float | None = None
        if not ephemeral:
            stamp = datetime.fromtimestamp(self.started_at).strftime("%Y-%m-%d_%H-%M-%S")
            name = "_".join(filter(None, (stamp, slugify(self.title))))
            self.path = private_dir(sessions_dir) / f"{name}.md"

    def add(self, speaker: str, text: str, start: float, end: float) -> Utterance:
        item = Utterance(speaker, text, start, end, seq=len(self.history) + 1)
        insort(self.history, item, key=lambda u: u.sort_key)
        in_order = self.history[-1] is item and len(self.history) > 1
        self._save(append=item if in_order else None)
        return item

    def close(self, ended_at: float | None = None) -> None:
        self._ended_at = time.time() if ended_at is None else ended_at
        if self.history:
            self._save()

    def _save(self, append: Utterance | None = None) -> None:
        if self.path is None:
            return
        try:
            # Depois de uma falha, o arquivo inteiro é refeito a partir da memória.
            if append is not None and not self.write_error:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(_markdown_line(append))
            else:
                tmp = self.path.with_suffix(".tmp")
                with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as f:
                    f.write(self._render())
                tmp.replace(self.path)
            self.write_error = ""
        except OSError as exc:
            # Disco cheio não pode derrubar a call: a fala segue na tela e o erro fica visível.
            self.write_error = f"não foi possível salvar a sessão ({exc.strerror})"

    def _render(self) -> str:
        started = datetime.fromtimestamp(self.started_at).strftime("%Y-%m-%d %H:%M:%S")
        title = f"{self.title} — {started}" if self.title else started
        body = "".join(map(_markdown_line, self.history))
        text = f"# Call {title}\n\n## Transcrição\n\n{body}"
        if self._ended_at is not None:
            text += (
                "\n---\n\n## Resumo da sessão\n\n"
                f"- **Duração:** {format_duration(self._ended_at - self.started_at)}\n"
                f"- **Falas registradas:** {len(self.history)}\n"
            )
        return text


def _markdown_line(u: Utterance) -> str:
    return f"- **[{u.clock}] {SPEAKERS[u.speaker]}:** {u.text}\n"


@dataclass(frozen=True)
class SavedSession:
    path: Path
    title: str
    utterances: int


def list_sessions(sessions_dir: Path, limit: int) -> list[SavedSession]:
    result = []
    for path in sorted(sessions_dir.glob("*.md"), reverse=True)[:limit]:  # o nome começa pela data
        heading, _, body = path.read_text(encoding="utf-8").partition("\n")
        count = sum(line.startswith("- **[") for line in body.splitlines())
        result.append(SavedSession(path, heading.removeprefix("# "), count))
    return result


def prune_sessions(sessions_dir: Path, days: float) -> list[Path]:
    cutoff = time.time() - days * 86400
    old = [p for p in sessions_dir.glob("*.md") if p.stat().st_mtime < cutoff]
    for path in old:
        path.unlink()
    return old
