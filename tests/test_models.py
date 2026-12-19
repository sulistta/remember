import hashlib
import io
from unittest import mock

import pytest

from remember import RememberError, models
from remember.models import VAD_MODEL, Model


@pytest.fixture
def model(tmp_path, monkeypatch):
    content = {name: f"conteúdo {name}".encode() for name in ("tokens", "encoder", "decoder", "joiner")}
    info = {name: (len(data), hashlib.sha256(data).hexdigest()) for name, data in content.items()}
    monkeypatch.setattr(models, "_TOKENS", info["tokens"])
    monkeypatch.setattr(models, "_DECODER", info["decoder"])
    monkeypatch.setattr(models, "_JOINER", info["joiner"])
    monkeypatch.setattr(models, "_ENCODERS", {320: info["encoder"]})
    return Model(tmp_path, 320)


def serve(url, timeout):
    return io.BytesIO(f"conteúdo {url.rsplit('/', 1)[1].split('.')[0]}".encode())


def test_download_is_verified_and_complete(model):
    progress = []
    with mock.patch("urllib.request.urlopen", serve):
        model.download(lambda done, total: progress.append((done, total)))
    assert model.missing() == []
    assert progress[-1][0] == progress[-1][1]


def test_corrupted_download_is_rejected(model):
    with mock.patch("urllib.request.urlopen", lambda url, timeout: io.BytesIO(b"lixo")), pytest.raises(RememberError):
        model.download(lambda *_: None)
    assert len(model.missing()) == 4
    assert not list(model.root.rglob("*.part"))


def test_truncated_file_counts_as_missing(model):
    model.tokens.write_bytes(b"x")
    assert model.tokens in model.missing()


def test_vad_is_bundled():
    assert VAD_MODEL.stat().st_size == 643854
