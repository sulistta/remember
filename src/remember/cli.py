"""Linha de comando do remember."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import wave
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from . import RememberError, clipboard, shortcuts, tui
from .audio import PACKET_SAMPLES, SAMPLE_RATE, snapshot
from .config import Config, data_dir, load_config, log_path, private_dir, socket_path
from .engine import Engine, Summary
from .models import CHUNKS_MS, Model
from .protocol import is_running, request
from .session import SPEAKERS, format_duration, list_sessions, prune_sessions
from .transcriber import Speech, Transcriber, load_recognizer, load_vad

_SESSION_OPTIONS = ("title", "ephemeral", "sink", "source", "chunk_ms")


def _session_config(args: argparse.Namespace) -> Config:
    given = {k: v for k in _SESSION_OPTIONS if (v := getattr(args, k)) is not None}
    return replace(load_config(), **given)


def _model(cfg: Config) -> Model:
    return Model(Path(cfg.model_dir).expanduser(), cfg.chunk_ms)


def _download(model: Model) -> None:
    def progress(done: int, total: int) -> None:
        print(f"\r  {done / 1e6:5.1f} / {total / 1e6:.1f} MB", end="", file=sys.stderr, flush=True)

    model.download(progress)
    print("\nModelo pronto. Daqui em diante tudo funciona sem internet.", file=sys.stderr)


def _ensure_model(cfg: Config) -> None:
    model = _model(cfg)
    if not model.missing() or not sys.stdin.isatty():
        return  # sem terminal para perguntar, o motor explica o que falta
    answer = input(f"O modelo de voz ainda não está aqui ({model.download_size() / 1e6:.0f} MB). Baixar agora? [S/n] ")
    if answer.strip().lower() in ("", "s", "sim"):
        _download(model)


def _print_summary(summary: Summary) -> None:
    if summary.path:
        print(f"Sessão salva: {summary.path}")
        print(f"  {summary.utterances} falas em {format_duration(summary.duration_s)}")
    elif summary.utterances:
        print("Encerrado. Nada foi salvo em disco.")
    else:
        print("Encerrado. Nenhuma fala registrada.")


def cmd_open(args: argparse.Namespace) -> None:
    """Abre a TUI; sem transcrição em andamento, começa uma neste terminal."""
    sock = socket_path()
    if is_running(sock):
        if any(getattr(args, name) is not None for name in _SESSION_OPTIONS):
            raise RememberError(
                "Já há uma transcrição em andamento e as opções não valeriam para ela.\n"
                "Abra com `remember` sem opções, ou encerre antes com `remember stop`."
            )
        try:
            stop = tui.run(sock, owns_engine=False)
        except tui.Disconnected as exc:
            print(exc)
            return
        if stop:
            cmd_stop(args)
        else:
            print("Tela fechada; a transcrição continua. Encerre com: remember stop")
        return

    cfg = _session_config(args)
    _ensure_model(cfg)
    print("Carregando…", flush=True)
    engine = Engine(cfg)
    engine.start()
    try:
        tui.run(sock, owns_engine=True)
    except tui.Disconnected:
        pass  # encerrado por `remember stop` ou por erro; wait() sabe qual
    finally:
        engine.request_stop()
        summary = engine.wait()
    if summary.write_error:
        print(engine.transcript)
        raise RememberError(f"Atenção: {summary.write_error}. A transcrição completa está acima.")
    _print_summary(summary)


def cmd_start(args: argparse.Namespace) -> None:
    cfg = _session_config(args)
    _ensure_model(cfg)
    private_dir(data_dir())
    with open(os.open(log_path(), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "w") as log:
        proc = subprocess.Popen(
            [sys.executable, "-m", "remember.engine"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
            start_new_session=True,
        )
    proc.stdin.write(json.dumps(asdict(cfg)))
    proc.stdin.close()
    line = proc.stdout.readline()  # só chega quando estiver transcrevendo, ou se falhar
    if not line:
        raise RememberError(f"A transcrição não iniciou. Detalhes em: {log_path()}")
    resp = json.loads(line)
    if "error" in resp:
        raise RememberError(resp["error"])
    print("Transcrevendo em segundo plano. Veja com `remember`, encerre com `remember stop`.")


def cmd_stop(_args: argparse.Namespace) -> None:
    summary = Summary(**request(socket_path(), "stop", timeout=None)["summary"])
    _print_summary(summary)
    if summary.write_error:
        raise RememberError(f"Atenção: {summary.write_error}.")


def cmd_status(_args: argparse.Namespace) -> None:
    st = request(socket_path(), "status")["state"]
    flags = [
        name for name, on in (("seu mic mudo", st["mic_muted"]), ("tela compartilhada", st["screen_shared"])) if on
    ]
    print(", ".join(["Pausado" if st["paused"] else "Ao vivo", *flags]))
    print(f"  Tempo:   {format_duration(time.time() - st['started_at'])}, {st['utterances']} falas")
    for speaker, name in SPEAKERS.items():
        print(f"  {name + ':':8s} {st['devices'][speaker] or 'nenhum dispositivo'}")
    print(f"  Arquivo: {st['session_file'] or 'nenhum (só na memória)'}")
    for problem in st["problems"]:
        print(f"  ⚠ {problem}")


def _transcript(args: argparse.Namespace) -> str:
    return request(socket_path(), "transcript", seconds=args.seconds, speaker=args.speaker)["text"]


def cmd_tail(args: argparse.Namespace) -> None:
    print(_transcript(args) or "(sem falas nesse período)")


def cmd_copy(args: argparse.Namespace) -> None:
    text = _transcript(args)
    if not text:
        raise RememberError("Nada para copiar nesse período.")
    clipboard.copy(text)
    print("Copiado.")


def cmd_pause(_args: argparse.Namespace) -> None:
    request(socket_path(), "pause", on=True)
    print("Pausado.")


def cmd_resume(_args: argparse.Namespace) -> None:
    request(socket_path(), "pause", on=False)
    print("Ao vivo.")


def cmd_devices(_args: argparse.Namespace) -> None:
    graph = snapshot()
    defaults = graph.defaults.values()
    for title, sinks in (("Saídas (áudio do cliente)", True), ("Microfones (você)", False)):
        print(f"{title}:")
        for device in sorted(graph.devices(), key=lambda d: d.description):
            if device.is_sink == sinks:
                print(f"  {'*' if device.name in defaults else ' '} {device.description}\n      {device.name}")
    print("* = padrão do sistema, seguido automaticamente")


def cmd_sessions(args: argparse.Namespace) -> None:
    sessions_dir = Path(load_config().sessions_dir).expanduser()
    if args.prune_days is not None:
        print(f"{len(prune_sessions(sessions_dir, args.prune_days))} sessão(ões) removida(s).")
        return
    for s in list_sessions(sessions_dir, args.limit):
        print(f"{s.title}  ({s.utterances} falas)\n    {s.path}")


def cmd_download_model(args: argparse.Namespace) -> None:
    cfg = load_config()
    model = _model(replace(cfg, chunk_ms=args.chunk_ms or cfg.chunk_ms))
    if model.missing():
        _download(model)
    else:
        print("O modelo já está baixado.")


def cmd_test_wav(args: argparse.Namespace) -> None:
    """Passa um WAV pelo mesmo caminho do áudio ao vivo e mede o custo."""
    with wave.open(str(args.wav), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            raise RememberError(
                "Use um WAV mono de 16 kHz e 16 bits. Para converter:\n"
                f"  ffmpeg -i {args.wav} -ar 16000 -ac 1 -sample_fmt s16 convertido.wav"
            )
        audio = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    cfg = load_config()
    model = _model(replace(cfg, chunk_ms=args.chunk_ms or cfg.chunk_ms))
    if model.missing():
        raise RememberError("Modelo não encontrado. Baixe uma vez com: remember download-model")

    def show(speech: Speech) -> None:
        if speech.final:
            print(f"[{format_duration(speech.start)}] {speech.text}")

    transcriber = Transcriber(load_recognizer(model, cfg.num_threads), load_vad, show)
    began = time.process_time()
    for i in range(0, len(audio) - PACKET_SAMPLES + 1, PACKET_SAMPLES):
        transcriber.feed("cliente", audio[i : i + PACKET_SAMPLES], (i + PACKET_SAMPLES) / SAMPLE_RATE)
    transcriber.flush()
    seconds = len(audio) / SAMPLE_RATE
    cpu = 100 * (time.process_time() - began) / seconds
    print(f"\n{seconds:.1f}s de áudio, {cpu:.1f}% de um núcleo em tempo real")


def cmd_install_shortcuts(_args: argparse.Namespace) -> None:
    shortcuts.install()
    print(f"Atalho instalado: {shortcuts.BINDING} copia os últimos 60s.")


def cmd_uninstall_shortcuts(_args: argparse.Namespace) -> None:
    shortcuts.uninstall()
    print("Atalho removido.")


def _positive_days(text: str) -> float:
    days = float(text)
    if days <= 0:
        raise argparse.ArgumentTypeError("use um número de dias maior que zero")
    return days


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="remember",
        description="Transcrição local de calls em tempo real. Sem comando, abre a tela.",
    )
    commands = parser.add_subparsers(dest="command", metavar="comando")

    def command(name: str, func: object, help_: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=help_, description=help_)
        sub.set_defaults(func=func)
        return sub

    def session_options(p: argparse.ArgumentParser) -> None:
        p.add_argument("--title", help="nome da call, usado no arquivo")
        p.add_argument("--ephemeral", action="store_true", default=None, help="não salva nada em disco")
        p.add_argument("--sink", help="fixa a saída de áudio do cliente (veja `devices`)")
        p.add_argument("--source", help="fixa o seu microfone (veja `devices`)")
        p.add_argument("--chunk-ms", type=int, choices=CHUNKS_MS, help="menor = mais rápido; maior = mais preciso")

    def period_options(p: argparse.ArgumentParser) -> None:
        p.add_argument("--seconds", type=float, default=60.0, help="período; 0 = sessão inteira (padrão: 60)")
        p.add_argument("--speaker", choices=tuple(SPEAKERS))

    session_options(parser)
    parser.set_defaults(func=cmd_open)
    session_options(command("start", cmd_start, "transcreve em segundo plano"))
    command("stop", cmd_stop, "encerra e salva")
    command("status", cmd_status, "mostra o estado atual")
    command("pause", cmd_pause, "pausa a transcrição")
    command("resume", cmd_resume, "retoma a transcrição")
    period_options(command("tail", cmd_tail, "mostra as falas recentes"))
    period_options(command("copy", cmd_copy, "copia as falas recentes"))
    sessions = command("sessions", cmd_sessions, "lista as sessões salvas")
    sessions.add_argument("--limit", type=int, default=20)
    sessions.add_argument("--prune-days", type=_positive_days, help="apaga as sessões mais antigas que N dias")
    command("devices", cmd_devices, "lista os dispositivos de áudio")
    command("download-model", cmd_download_model, "baixa o modelo de voz").add_argument(
        "--chunk-ms", type=int, choices=CHUNKS_MS
    )
    test_wav = command("test-wav", cmd_test_wav, "transcreve um WAV e mede o desempenho")
    test_wav.add_argument("wav", type=Path)
    test_wav.add_argument("--chunk-ms", type=int, choices=CHUNKS_MS)
    command("install-shortcuts", cmd_install_shortcuts, f"cria o atalho global {shortcuts.BINDING} no GNOME")
    command("uninstall-shortcuts", cmd_uninstall_shortcuts, "remove o atalho global")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        args.func(args)
    except (RememberError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0
