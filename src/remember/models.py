"""Modelo PT-BR: manifesto fixado por revisão e SHA-256, e download explícito."""

from __future__ import annotations

import hashlib
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import RememberError

_REPO = "lgris/zipformer-m-streaming-pt-telefonia"
_REVISION = "2b3467732e8e9a2901c89cbbae62ec43d947b3bd"
_TOKENS = (4614, "08e594b5ba4c58ba5347bae1fb3d95a7304a483a1759f61e74e3d0781779b3cc")
_DECODER = (540689, "1cc093b5b590250ae4e37c45e930d563a8c850816a3afa9bd67d19a4c5222836")
_JOINER = (259417, "0db40bbd6c864dc028df1d709a3658c3770dfb7db739fc191e4cf35d1f5383ef")
_ENCODERS = {
    160: (70489381, "c1fffa8176f66cb38701812dc52550e0f80dd132b5b4be29f1aa4181ddab8449"),
    320: (70489381, "2903db60f44409f292c504d5a829c18356f715190789edf3a99cdbc143d8b0b3"),
    640: (70487305, "9095f9e300120a511e42cf2d752fa9adc3073881f61f0dc9fb788471a1d1caf8"),
}
CHUNKS_MS = tuple(_ENCODERS)

# Silero VAD (MIT), distribuído junto com o app: detecta voz em qualquer volume.
VAD_MODEL = Path(__file__).parent / "assets" / "silero_vad.onnx"


@dataclass(frozen=True)
class Model:
    """Arquivos do modelo para um tamanho de chunk."""

    root: Path
    chunk_ms: int

    @property
    def tokens(self) -> Path:
        return self.root / "tokens.txt"

    def part(self, name: str) -> Path:
        return self.root / f"chunk-{self.chunk_ms}ms" / f"{name}.int8.onnx"

    def _manifest(self) -> dict[Path, tuple[int, str]]:
        return {
            self.tokens: _TOKENS,
            self.part("encoder"): _ENCODERS[self.chunk_ms],
            self.part("decoder"): _DECODER,
            self.part("joiner"): _JOINER,
        }

    def missing(self) -> list[Path]:
        """Arquivos ausentes ou com tamanho errado (o SHA-256 é conferido no download)."""
        return [p for p, (size, _) in self._manifest().items() if not p.is_file() or p.stat().st_size != size]

    def download_size(self) -> int:
        manifest = self._manifest()
        return sum(manifest[p][0] for p in self.missing())

    def download(self, on_progress: Callable[[int, int], None]) -> None:
        manifest = self._manifest()
        total, done = self.download_size(), 0
        for dest in self.missing():
            dest.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/{_REPO}/resolve/{_REVISION}/{dest.relative_to(self.root)}"
            part = dest.with_name(dest.name + ".part")
            digest = hashlib.sha256()
            try:
                with urllib.request.urlopen(url, timeout=30) as resp, open(part, "wb") as out:
                    while buf := resp.read(256 * 1024):
                        out.write(buf)
                        digest.update(buf)
                        done += len(buf)
                        on_progress(done, total)
                if digest.hexdigest() != manifest[dest][1]:
                    raise RememberError(f"{dest.name} chegou corrompido; rode o download de novo.")
                part.replace(dest)
            except OSError as exc:
                raise RememberError(f"Falha ao baixar {dest.name}: {exc}") from exc
            finally:
                part.unlink(missing_ok=True)
