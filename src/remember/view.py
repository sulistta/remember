"""Layout da TUI: funções puras que transformam estado em linhas de texto."""

from __future__ import annotations

import functools
import math
import textwrap
import unicodedata
from dataclasses import dataclass

from .session import SPEAKERS, Utterance

KEYS = (
    ("q", "sair"),
    ("p", "pausar/retomar"),
    ("m", "mudo no seu mic"),
    ("c", "copiar 60s"),
    ("C", "copiar tudo"),
    ("/", "buscar"),
    ("f", "filtrar canal"),
    ("v", "texto p/ mouse"),
    ("i", "dispositivos"),
    ("?", "ajuda"),
)

HELP = """\
q            sair (duas vezes, se a transcrição roda neste terminal)
Q            encerrar a transcrição em segundo plano
p            pausar / retomar; pausar descarta a frase em andamento
m            mutar / reativar só o seu microfone aqui (não afeta a call)
c            copiar os últimos 60 segundos
C            copiar a sessão inteira
/            buscar nas falas; Enter mantém, Esc limpa
f            mostrar só Cliente, só Você ou todos
v            texto simples, para selecionar com o mouse
i            dispositivos de áudio e arquivo da sessão
↑ ↓  k j     rolar uma linha
PgUp PgDn    rolar uma página
g  Home      ir para o início
G  End       voltar ao vivo

Cópias respeitam a busca e o filtro ativos."""


def char_width(ch: str) -> int:
    if unicodedata.combining(ch):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in "WF" else 1


def text_width(text: str) -> int:
    return sum(map(char_width, text))


def clip(text: str, width: int) -> str:
    used = 0
    for i, ch in enumerate(text):
        used += char_width(ch)
        if used > width:
            return text[: max(0, i - 1)] + "…" if width > 1 else ""
    return text


def level_bar(level: float, width: int) -> str:
    """Nível em escala de decibéis (-60 a -10 dB), como o ouvido percebe."""
    db = 20 * math.log10(level) if level > 0 else -60.0
    filled = round(max(0.0, min(1.0, (db + 60) / 50)) * width)
    return "█" * filled + "·" * (width - filled)


def normalize(text: str) -> str:
    """Minúsculas e sem acento, para a busca encontrar "voce" em "Você"."""
    decomposed = unicodedata.normalize("NFD", text.casefold())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def select(items: list[Utterance], speaker: str | None, query: str) -> list[Utterance]:
    needle = normalize(query.strip())
    return [u for u in items if speaker in (None, u.speaker) and needle in normalize(u.text)]


@dataclass(frozen=True)
class Row:
    speaker: str
    clock: str  # vazio nas linhas de continuação
    label: str  # só quando muda quem fala
    text: str


@functools.lru_cache(maxsize=20000)
def _wrap(text: str, width: int) -> tuple[str, ...]:
    return tuple(textwrap.wrap(text, width, break_on_hyphens=False))


def gutter_width(width: int) -> int:
    return 18 if width >= 60 else 8


def layout(items: list[Utterance], width: int, previous: str | None = None) -> list[Row]:
    """Quebra as falas na largura dada; `previous` é quem falou logo antes."""
    gutter = gutter_width(width)
    compact = gutter == 8
    rows = []
    for u in items:
        name = SPEAKERS[u.speaker]
        label = "" if u.speaker == previous else (name[0] if compact else name)
        clock = u.clock[:5] if compact else u.clock
        text = u.text if u.seq else u.text + "…"
        for i, line in enumerate(_wrap(text, max(8, width - gutter))):
            rows.append(Row(u.speaker, "" if i else clock, "" if i else label, line))
        previous = u.speaker
    return rows


def footer(width: int) -> str:
    """Tantas teclas quanto couberem; a ajuda está sempre entre elas."""
    hints = [f"{key} {label}" for key, label in KEYS]
    help_hint = hints.pop()
    shown: list[str] = []
    for hint in hints:
        if text_width("  ".join([*shown, hint, help_hint])) > width:
            break
        shown.append(hint)
    return "  ".join([*shown, help_hint])
