import json

import pytest

from remember import RememberError
from remember.config import Config, load_config, runtime_dir


@pytest.fixture
def config_file(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    (tmp_path / "remember").mkdir()
    return tmp_path / "remember" / "config.json"


def test_missing_file_uses_defaults(config_file):
    assert load_config() == Config()


def test_valid_file(config_file):
    config_file.write_text(json.dumps({"chunk_ms": 640}))
    assert load_config().chunk_ms == 640


@pytest.mark.parametrize(
    "content", ["{", "[]", '{"limiar": 1}', '{"chunk_ms": "320"}', '{"chunk_ms": 100}', '{"num_threads": 0}']
)
def test_invalid_file_is_reported_not_ignored(config_file, content):
    config_file.write_text(content)
    with pytest.raises(RememberError):
        load_config()


def test_runtime_dir_is_required(monkeypatch):
    monkeypatch.delenv("XDG_RUNTIME_DIR")
    with pytest.raises(RememberError):
        runtime_dir()
