"""Interface de terminal: um cliente do motor, em uma única thread orientada a eventos."""

from __future__ import annotations

import curses
import json
import locale
import selectors
import signal
import socket
import sys
import time
from pathlib import Path
from typing import Any

from . import RememberError, clipboard
from .protocol import connect, encode, request
from .session import SPEAKERS, Utterance, format_duration, format_transcript, since
from .view import HELP, Row, clip, footer, gutter_width, layout, level_bar, select, text_width

_QUIT_CONFIRM_S = 3.0
_TOAST_S = 2.5
_COPY_S = 60.0
_CYAN, _GREEN, _RED, _YELLOW = 1, 2, 3, 4


class Disconnected(RememberError):
    """O motor encerrou enquanto a tela estava aberta."""


class Tui:
    def __init__(self, sock_file: Path, owns_engine: bool) -> None:
        self._sock_file = sock_file
        self._owns_engine = owns_engine
        self.stop_requested = False

        self.state: dict[str, Any] = {}
        self.levels = {"cliente": 0.0, "voce": 0.0}
        self.history: list[Utterance] = []
        self.live: list[Utterance] = []

        self._speaker: str | None = None
        self._query = ""
        self._searching = False
        self._show_info = False
        self._show_help = False
        self._top: int | None = None  # primeira linha visível; None = acompanhando ao vivo
        self._view = (0, 1)  # (total de linhas, altura) do último desenho
        self._toast = ("", 0.0)
        self._quit_armed_until = 0.0
        self._rows_cache: tuple[Any, list[Row]] = (None, [])

        self._sock: socket.socket
        self._buf = b""
        self._selector = selectors.DefaultSelector()
        self._scr: Any

    # --- eventos do motor ----------------------------------------------------------------

    def connect(self) -> None:
        self._sock = connect(self._sock_file)
        self._sock.sendall(encode({"cmd": "subscribe"}))
        self._selector.register(self._sock, selectors.EVENT_READ)
        self._selector.register(sys.stdin, selectors.EVENT_READ)
        while not self.state:
            self._receive()

    def _receive(self) -> None:
        data = self._sock.recv(1 << 20)
        if not data:
            raise Disconnected("A transcrição foi encerrada.")
        *lines, self._buf = (self._buf + data).split(b"\n")
        for line in lines:
            self.apply(json.loads(line))

    def apply(self, event: dict[str, Any]) -> None:
        match event["type"]:
            case "init":
                self.state = event["state"]
                self.history = [Utterance(**u) for u in event["utterances"]]
                self.live = [Utterance(**u) for u in event["live"]]
            case "final":
                self.history.append(Utterance(**event["utterance"]))
                self.history.sort(key=lambda u: u.sort_key)
            case "live":
                self.live = [Utterance(**u) for u in event["utterances"]]
            case "state":
                self.state = event["state"]
            case "levels":
                self.levels = event["levels"]
            case "shutdown":
                raise Disconnected("A transcrição foi encerrada.")

    def _wait_events(self) -> bool:
        """Dorme até algo acontecer; devolve True se há teclas para ler."""
        # Os níveis de áudio chegam 5x por segundo e mantêm relógio e avisos em dia.
        ready = {key.fileobj for key, _ in self._selector.select()}
        if self._sock in ready:
            self._receive()
        return sys.stdin in ready

    # --- laço principal ------------------------------------------------------------------

    def run(self, scr: Any) -> None:
        self._scr = scr
        curses.curs_set(0)
        curses.use_default_colors()
        for pair, color in (
            (_CYAN, curses.COLOR_CYAN),
            (_GREEN, curses.COLOR_GREEN),
            (_RED, curses.COLOR_RED),
            (_YELLOW, curses.COLOR_YELLOW),
        ):
            curses.init_pair(pair, color, -1)
        scr.nodelay(True)
        self._draw()
        while True:
            self._wait_events()
            while (key := self._read_key()) is not None:
                if self._handle_key(key):
                    return
            self._draw()

    def _read_key(self) -> str | int | None:
        try:
            return self._scr.get_wch()
        except curses.error:  # é assim que o curses diz "nenhuma tecla"
            return None

    def _handle_key(self, key: str | int) -> bool:
        """Devolve True para sair."""
        if key == curses.KEY_RESIZE:
            return False
        if self._searching:
            self._edit_search(key)
            return False
        if self._show_help:
            self._show_help = False
            return False
        page = max(1, self._view[1] - 1)
        match key:
            case "q" | "Q":
                return self._quit(stop=self._owns_engine or key == "Q")
            case "p":
                self._command("pause", not self.state["paused"])
            case "m":
                self._command("mute", not self.state["mic_muted"])
            case "c":
                self._copy(_COPY_S, "últimos 60s")
            case "C":
                self._copy(0, "sessão inteira")
            case "/":
                self._searching = True
            case "f":
                order = [None, *SPEAKERS]
                self._speaker = order[(order.index(self._speaker) + 1) % len(order)]
                self._top = None
            case "\x1b":
                self._speaker, self._query, self._top = None, "", None
            case "i":
                self._show_info = not self._show_info
            case "v":
                self._plain_text()
            case "?":
                self._show_help = True
            case "k" | curses.KEY_UP:
                self._scroll(-1)
            case "j" | curses.KEY_DOWN:
                self._scroll(1)
            case curses.KEY_PPAGE:
                self._scroll(-page)
            case curses.KEY_NPAGE:
                self._scroll(page)
            case "g" | curses.KEY_HOME:
                self._scroll(-self._view[0])
            case "G" | curses.KEY_END:
                self._top = None
        return False

    def _quit(self, stop: bool) -> bool:
        now = time.monotonic()
        if stop and now >= self._quit_armed_until:
            self._quit_armed_until = now + _QUIT_CONFIRM_S
            self._notify("De novo para encerrar e salvar", _QUIT_CONFIRM_S)
            return False
        self.stop_requested = stop
        return True

    def _edit_search(self, key: str | int) -> None:
        match key:
            case "\x1b":
                self._searching, self._query = False, ""
            case "\n" | "\r" | curses.KEY_ENTER:
                self._searching = False
            case curses.KEY_BACKSPACE | "\x7f" | "\b":
                self._query = self._query[:-1]
            case str() if key.isprintable():
                self._query += key
        self._top = None

    def _scroll(self, delta: int) -> None:
        total, height = self._view
        last = max(0, total - height)
        top = max(0, (last if self._top is None else self._top) + delta)
        self._top = None if top >= last else top

    def _notify(self, text: str, seconds: float = _TOAST_S) -> None:
        self._toast = (text, time.monotonic() + seconds)

    def _command(self, cmd: str, on: bool) -> None:
        try:
            self.state = request(self._sock_file, cmd, on=on)["state"]
        except RememberError as exc:
            self._notify(str(exc))

    def _selected(self) -> list[Utterance]:
        return select([*self.history, *self.live], self._speaker, self._query)

    def _copy(self, seconds: float, label: str) -> None:
        items = since(self._selected(), seconds)
        if not items:
            self._notify("Nada para copiar")
            return
        try:
            clipboard.copy(format_transcript(items))
        except RememberError as exc:
            self._notify(str(exc), 5.0)
        else:
            self._notify(f"Copiado: {label}{' (filtrado)' if self._query or self._speaker else ''}")

    def _plain_text(self) -> None:
        curses.endwin()
        print(f"\n{format_transcript(self._selected()) or '(sem falas)'}\n\n— Enter volta —", flush=True)
        while not self._wait_events():  # continua recebendo falas enquanto isso
            pass
        sys.stdin.readline()
        self._scr.refresh()

    # --- desenho -------------------------------------------------------------------------

    def _put(self, y: int, x: int, text: str, attr: int = 0) -> int:
        """Escreve sem passar da borda e devolve a coluna seguinte."""
        height, width = self._scr.getmaxyx()
        # A última célula da tela não é gravável no curses.
        text = clip(text, width - x - (y == height - 1))
        if text and y < height:
            self._scr.addstr(y, x, text, attr)
        return x + text_width(text)

    def _draw(self) -> None:
        scr = self._scr
        scr.erase()
        height, width = scr.getmaxyx()
        if height < 6 or width < 30:
            self._put(0, 0, "Aumente o terminal")
            scr.refresh()
            return
        y = self._draw_header(width)
        bottom = height - 2
        if self._show_help:
            for line in HELP.splitlines()[: bottom - y]:
                self._put(y, 1, line)
                y += 1
        else:
            self._draw_transcript(y, bottom, width)
        self._draw_footer(height, width)
        scr.refresh()

    def _draw_header(self, width: int) -> int:
        bold = curses.A_BOLD
        paused = self.state["paused"]
        x = self._put(
            0, 0, "PAUSADO" if paused else "● AO VIVO", bold | curses.color_pair(_YELLOW if paused else _GREEN)
        )
        x = self._put(0, x + 1, format_duration(time.time() - self.state["started_at"]))
        for active, text, color in (
            (self.state["mic_muted"], "MIC MUDO", _YELLOW),
            (self.state["ephemeral"], "NÃO SALVA", _YELLOW),
            (self.state["screen_shared"], "TELA COMPARTILHADA", _RED),
        ):
            if active:
                x = self._put(0, x + 1, f"[{text}]", bold | curses.color_pair(color))
        wide = width >= 60
        bars = [
            f"{name if wide else name[0]} {level_bar(self.levels[spk], 6 if wide else 3)}"
            for spk, name in SPEAKERS.items()
        ]
        meter = "  ".join(bars)
        if x + 2 + text_width(meter) <= width:
            self._put(0, width - text_width(meter), meter, curses.A_DIM)
        y = 1
        for problem in self.state["problems"]:
            self._put(y, 0, f"⚠ {problem}", bold | curses.color_pair(_RED))
            y += 1
        if self._show_info:
            for line in self._info_lines():
                self._put(y, 0, line, curses.A_DIM)
                y += 1
        self._put(y, 0, "─" * width, curses.A_DIM)
        tags = [SPEAKERS[self._speaker]] if self._speaker else []
        if self._query and not self._searching:
            tags.append(f'"{self._query}"')
        if tags:
            self._put(y, 2, f" só {' + '.join(tags)} · Esc mostra tudo ", bold | curses.color_pair(_YELLOW))
        elif self.state["title"]:
            self._put(y, 2, f" {self.state['title']} ", curses.A_DIM)
        return y + 1

    def _info_lines(self) -> list[str]:
        lines = [f"{name}: {self.state['devices'][spk] or 'nenhum dispositivo'}" for spk, name in SPEAKERS.items()]
        return [*lines, f"Arquivo: {self.state['session_file'] or 'nenhum (só na memória)'}"]

    def _rows(self, width: int) -> list[Row]:
        # O histórico só é refeito quando muda; o texto ao vivo, a cada atualização.
        key = (len(self.history), width, self._speaker, self._query)
        if self._rows_cache[0] != key:
            self._rows_cache = (key, layout(select(self.history, self._speaker, self._query), width))
        done = self._rows_cache[1]
        previous = done[-1].speaker if done else None
        return done + layout(select(self.live, self._speaker, self._query), width, previous)

    def _draw_transcript(self, top: int, bottom: int, width: int) -> None:
        height = max(1, bottom - top)
        rows = self._rows(width)
        self._view = (len(rows), height)
        if not rows:
            self._draw_empty(top)
            return
        first = max(0, len(rows) - height)
        if self._top is not None:
            if self._top >= first:
                self._top = None
            else:
                first = self._top
        gutter = gutter_width(width)
        for y, row in enumerate(rows[first : first + height], top):
            x = self._put(y, 0, row.clock, curses.A_DIM)
            color = curses.color_pair(_CYAN if row.speaker == "cliente" else _GREEN)
            self._put(y, x + 1, row.label, color | curses.A_BOLD)
            self._put(y, gutter, row.text)

    def _draw_empty(self, y: int) -> None:
        if self._query or self._speaker:
            self._put(y, 1, "Nenhuma fala com este filtro.", curses.A_DIM)
            return
        self._put(y, 1, "Ouvindo. As falas aparecem aqui.", curses.A_DIM)
        for i, line in enumerate(self._info_lines(), y + 1):
            self._put(i, 1, line, curses.A_DIM)

    def _draw_footer(self, height: int, width: int) -> None:
        self._put(height - 2, 0, "─" * width, curses.A_DIM)
        if self._top is not None:
            below = self._view[0] - self._view[1] - self._top
            text = f" ↓ mais {below} · End volta ao vivo "
            self._put(height - 2, width - text_width(text) - 1, text, curses.A_BOLD | curses.color_pair(_YELLOW))
        if self._searching:
            self._put(height - 1, 0, f"Buscar: {self._query}▏  Enter mantém · Esc limpa")
            return
        text, until = self._toast
        if time.monotonic() < until:
            self._put(height - 1, 0, text, curses.A_BOLD | curses.color_pair(_YELLOW))
        else:
            self._put(height - 1, 0, footer(width - 1), curses.A_DIM)


class _Terminated(BaseException):
    pass


def run(sock_file: Path, owns_engine: bool) -> bool:
    """Abre a tela até o usuário sair. Devolve True se ele pediu para encerrar a transcrição."""

    def terminate(*_: Any) -> None:
        for sig in (signal.SIGHUP, signal.SIGTERM):
            signal.signal(sig, signal.SIG_IGN)
        raise _Terminated

    for sig in (signal.SIGHUP, signal.SIGTERM):  # fechar a janela do terminal também salva
        signal.signal(sig, terminate)
    signal.signal(signal.SIGTSTP, signal.SIG_IGN)  # Ctrl+Z congelaria a transcrição no meio da call
    locale.setlocale(locale.LC_ALL, "")

    tui = Tui(sock_file, owns_engine)
    try:
        tui.connect()
        curses.set_escdelay(25)
        curses.wrapper(tui.run)
    except (KeyboardInterrupt, _Terminated):
        return owns_engine
    return tui.stop_requested
