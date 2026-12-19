import os
import stat
import time
from unittest import mock

import pytest

from remember.session import SessionStore, Utterance, format_transcript, list_sessions, prune_sessions, since


def read(store):
    return store.path.read_text(encoding="utf-8")


def test_file_is_private_and_always_chronological(tmp_path):
    store = SessionStore(tmp_path / "s", title="Reunião Acme!", started_at=1000.0)
    store.add("voce", "uhum", 1003.0, 1004.0)
    store.add("cliente", "frase longa", 1000.0, 1010.0)
    store.add("cliente", "depois", 1012.0, 1014.0)
    text = read(store)
    assert text.index("frase longa") < text.index("uhum") < text.index("depois")
    assert store.path.name.endswith("_reunião-acme.md")
    assert stat.S_IMODE(store.path.stat().st_mode) == 0o600
    assert stat.S_IMODE(store.path.parent.stat().st_mode) == 0o700


def test_close_writes_summary(tmp_path):
    store = SessionStore(tmp_path, started_at=1000.0)
    store.add("cliente", "oi", 1001.0, 1002.0)
    store.close(ended_at=1200.0)
    assert "**Duração:** 3:20" in read(store)
    assert "**Falas registradas:** 1" in read(store)


def test_session_without_speech_leaves_no_file(tmp_path):
    SessionStore(tmp_path).close()
    assert list(tmp_path.iterdir()) == []


def test_ephemeral_never_touches_disk(tmp_path):
    store = SessionStore(tmp_path / "s", ephemeral=True)
    store.add("cliente", "segredo", 1.0, 2.0)
    store.close()
    assert list(tmp_path.iterdir()) == []
    assert len(store.history) == 1


def test_disk_failure_keeps_speech_and_rewrites_everything_later(tmp_path):
    store = SessionStore(tmp_path)
    store.add("voce", "primeira", 1.0, 2.0)
    with mock.patch("builtins.open", side_effect=OSError(28, "disco cheio")):
        store.add("voce", "segunda", 3.0, 4.0)
    assert "disco cheio" in store.write_error
    store.add("voce", "terceira", 5.0, 6.0)
    assert store.write_error == ""
    assert [read(store).count(w) for w in ("primeira", "segunda", "terceira")] == [1, 1, 1]


def test_since_and_transcript_mark_live_text():
    items = [
        Utterance("cliente", "antiga", 10, 20, 1),
        Utterance("voce", "nova", 90, 95, 2),
        Utterance("cliente", "agora", 98, 99),
    ]
    assert [u.text for u in since(items, 60, now=100)] == ["nova", "agora"]
    assert since(items, 0) == items
    assert format_transcript(items[1:]).splitlines()[0].endswith("Você: nova")
    assert format_transcript(items).endswith("Cliente: agora…")


def test_list_and_prune(tmp_path):
    for started, title in ((1000.0, "antiga"), (200000.0, "nova")):
        store = SessionStore(tmp_path, title=title, started_at=started)
        store.add("cliente", "oi", started, started + 1)
        store.close(started + 2)
    newest, oldest = list_sessions(tmp_path, 10)
    assert newest.title.startswith("Call nova")
    assert newest.utterances == 1
    past = time.time() - 10 * 86400
    os.utime(oldest.path, (past, past))
    assert prune_sessions(tmp_path, 5) == [oldest.path]
    assert list_sessions(tmp_path, 10) == [newest]


@pytest.mark.parametrize("content", ["", "qualquer coisa"])
def test_foreign_markdown_does_not_break_listing(tmp_path, content):
    (tmp_path / "x.md").write_text(content)
    assert list_sessions(tmp_path, 10)[0].utterances == 0
