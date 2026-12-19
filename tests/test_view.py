import pytest

from remember.session import Utterance
from remember.view import clip, footer, layout, level_bar, select, text_width


def utt(speaker, text, seq=1):
    return Utterance(speaker, text, 1000.0, 1001.0, seq)


def test_layout_labels_only_speaker_changes_and_aligns_text():
    rows = layout([utt("cliente", "um dois " * 20), utt("cliente", "mais"), utt("voce", "ok")], 60)
    assert rows[0].label == "Cliente"
    assert rows[1].clock == rows[1].label == ""
    assert [r.label for r in rows if r.text in ("mais", "ok")] == ["", "Você"]
    assert all(text_width(r.text) <= 42 for r in rows)


def test_live_text_is_marked_and_continues_previous_speaker():
    (row,) = layout([utt("cliente", "falando", seq=0)], 80, previous="cliente")
    assert (row.label, row.text) == ("", "falando…")


def test_narrow_terminal_uses_compact_gutter():
    (row,) = layout([utt("voce", "ok")], 40)
    assert row.label == "V"
    assert len(row.clock) == 5


def test_search_ignores_case_and_accents():
    items = [utt("cliente", "Revisão amanhã"), utt("voce", "ok")]
    assert select(items, None, "revisao AMANHA") == items[:1]
    assert select(items, "voce", "") == items[1:]


def test_level_bar_shows_quiet_voice():
    assert level_bar(0.0, 6) == "······"
    assert level_bar(0.005, 6).startswith("█")
    assert level_bar(1.0, 6) == "██████"


@pytest.mark.parametrize("width", [30, 45, 80, 200])
def test_footer_fits_and_always_offers_help(width):
    assert text_width(footer(width)) <= width
    assert footer(width).endswith("? ajuda")


def test_clip_respects_wide_characters():
    assert clip("abc", 3) == "abc"
    assert clip("abcd", 3) == "ab…"
    assert text_width(clip("日本語", 4)) <= 4
