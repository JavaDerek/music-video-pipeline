"""Punctuation-only lyric tokens and the word-position map (issue #130).

An operator may write punctuation as its own token -- a dash between phrases,
``Free your head -``. Forced alignment does not keep it as a word: stable-ts
(after whisper) merges a leading ``-`` into the *following* word, so the
aligner hands back ``" - Don't"`` where the lyrics hold two tokens. Mapping
aligned words back to lyric words **by position** then gives every later word
its neighbour's timing and its neighbour's line -- silently.

These tests drive the real :func:`~music_video_maker.alignment.align` path
with the stable-ts model injected, shaped the way stable-ts returns the
merge, and pin two things: every lyric word keeps its own word's timing and
its own line's characters; and an alignment with no punctuation-only tokens
comes out byte-identical to the pre-#130 code (a golden recorded from it).
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from music_video_maker.alignment import align
from music_video_maker.lyrics import parse_lyrics_text
from tests.harness.factories import make_cast_dict, write_silent_wav

CAST = make_cast_dict()
DEFAULT_LEAD = "Dianne"
GOLDEN = Path(__file__).parent / "fixtures" / "alignment" / "no_punctuation_golden.json"

DASHES = ["-", "--", "–", "—"]  # hyphen-minus, double hyphen, en dash, em dash


def _w(word: str, start: float, end: float) -> SimpleNamespace:
    return SimpleNamespace(word=word, start=start, end=end, probability=0.99)


def _seg(words: list[SimpleNamespace], text: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        text=text if text is not None else "".join(w.word for w in words),
        start=words[0].start if words else 0.0,
        end=words[-1].end if words else 0.0,
        words=words,
    )


def _timed(*words: str, start: float, step: float = 1.0) -> list[SimpleNamespace]:
    """Consecutive one-``step`` words from ``start``, each with a leading
    space the way stable-ts writes them."""
    return [
        _w(f" {word}", start + i * step, start + (i + 1) * step) for i, word in enumerate(words)
    ]


def _align(tmp_path, doc, raw, seconds=60.0, **kwargs):
    model = MagicMock()
    model.align.return_value = SimpleNamespace(segments=raw, language="en")
    audio = write_silent_wav(tmp_path / "master.wav", seconds=seconds)
    return align(audio, doc, model=model, **kwargs)


# -- characters follow the lyric line, not a shifted word position ---------- #


@pytest.mark.parametrize("dash", DASHES)
def test_a_dash_merged_into_the_next_word_does_not_shift_the_next_lines_singer(tmp_path, dash):
    doc = parse_lyrics_text(
        f"[Dianne]\nFree your head {dash}\n[Marcus]\nDon't be led!\n", CAST, DEFAULT_LEAD
    )
    raw = [
        _seg(_timed("Free", "your", "head", start=0.0)),
        # stable-ts's shape: the standalone dash rides on the following word.
        _seg([_w(f" {dash} Don't", 4.0, 5.0)] + _timed("be", "led!", start=5.0)),
    ]

    result = _align(tmp_path, doc, raw)

    assert [s.characters for s in result.segments] == [("Dianne",), ("Marcus",)]


def test_several_dashes_on_one_line_do_not_push_later_lines_onto_the_wrong_singer(tmp_path):
    doc = parse_lyrics_text(
        "[Dianne]\none - two -- three – four — five\n"
        "[Marcus]\nsix seven\n"
        "[Dianne]\neight nine\n",
        CAST,
        DEFAULT_LEAD,
    )
    raw = [
        _seg(
            _timed("one", start=0.0)
            + [_w(" - two", 1.0, 2.0), _w(" -- three", 2.0, 3.0)]
            + [_w(" – four", 3.0, 4.0), _w(" — five", 4.0, 5.0)]
        ),
        _seg(_timed("six", "seven", start=6.0)),
        _seg(_timed("eight", "nine", start=9.0)),
    ]

    result = _align(tmp_path, doc, raw)

    assert [s.characters for s in result.segments] == [("Dianne",), ("Marcus",), ("Dianne",)]


def test_a_standalone_dash_the_aligner_keeps_as_its_own_word_still_maps(tmp_path):
    """The other shape: the aligner keeps the dash as a (zero-content) word.
    Positional mapping already handled it; the text mapping must too."""
    doc = parse_lyrics_text(
        "[Dianne]\nFree your head —\n[Marcus]\nDon't be led!\n", CAST, DEFAULT_LEAD
    )
    raw = [
        _seg(_timed("Free", "your", "head", "—", start=0.0)),
        _seg(_timed("Don't", "be", "led!", start=5.0)),
    ]

    result = _align(tmp_path, doc, raw)

    assert [s.characters for s in result.segments] == [("Dianne",), ("Marcus",)]


# -- counterpoint: spine words keep their own timing ------------------------ #

_BLOCK = """[Dianne]
A line before the block
[simultaneously]
  [Dianne & Marcus]
  Free your mind
  while there's time        @on Marcus "con|[fess]|ion"
  Free your head {dash}          @on Marcus "said"
  Don't be led!             @on Marcus "de|[press]|ion"
  [Marcus]
  if there's a time for confession
  every word you ever said
  lifting off the old depression
  nothing more is left to say
[/simultaneously]
"""


def _block_raw(dash: str) -> list[SimpleNamespace]:
    # Spine phrases at 3, 7, 11, 15 s, one second a word.
    return [
        _seg(_timed("A", "line", "before", "the", "block", start=0.0, step=0.4)),
        _seg(_timed("Free", "your", "mind", start=3.0)),
        _seg(_timed("while", "there's", "time", start=7.0)),
        _seg(_timed("Free", "your", "head", start=11.0)),
        _seg([_w(f" {dash} Don't", 15.0, 16.0)] + _timed("be", "led!", start=16.0)),
    ]


@pytest.mark.parametrize("dash", DASHES)
def test_an_anchor_on_the_word_after_a_dash_pins_to_that_word(tmp_path, dash):
    """The issue's evidence: "Don't" took the timing of "be". The anchor on
    ``Don't be led!`` must pin "de|[press]|ion" to Don't's start (15 s)."""
    doc = parse_lyrics_text(_BLOCK.format(dash=dash), CAST, DEFAULT_LEAD)

    result = _align(tmp_path, doc, _block_raw(dash))

    by_text = {s.text: s for s in result.concurrent_segments}
    assert [s.placement for s in result.concurrent_segments] == ["anchored"] * 4
    # "lifting off the old de|[press]|ion": "press" is the middle third of
    # "depression", pinned to 15.0 s.
    depression = by_text["lifting off the old depression"].words[4]
    third = (depression.end - depression.start) / 3
    assert depression.start + third == pytest.approx(15.0)
    # "every word you ever said": "said" pinned to the start of "Free" (11 s).
    assert by_text["every word you ever said"].words[4].start == pytest.approx(11.0)


def test_spine_lyric_text_is_kept_exactly_as_the_aligner_returned_it(tmp_path):
    doc = parse_lyrics_text(_BLOCK.format(dash="-"), CAST, DEFAULT_LEAD)

    result = _align(tmp_path, doc, _block_raw("-"))

    assert [s.text for s in result.segments][-2:] == ["Free your head", "- Don't be led!"]
    assert [w.word for w in result.segments[-1].words] == [" - Don't", " be", " led!"]


# -- nothing else moved ------------------------------------------------------ #


def _no_punctuation_case() -> tuple[object, list[SimpleNamespace]]:
    """A deliberately busy alignment with no punctuation-only token: tag
    switches, a line regrouped across two segments, two lines regrouped into
    one, a segment with no word timings, trailing punctuation on words, and an
    anchored counterpoint block."""
    doc = parse_lyrics_text(
        "[Dianne]\nHello there, world!\nsecond line here\n"
        "[Marcus]\nthird line, again\nfourth\n"
        "[Dianne]\nfifth line\n" + _BLOCK.format(dash="").split("\n", 2)[2],
        CAST,
        DEFAULT_LEAD,
    )
    raw = [
        _seg(_timed("Hello", "there,", start=0.0, step=0.5)),
        _seg(_timed("world!", "second", "line", "here", start=1.2, step=0.5)),
        _seg(_timed("third", "line,", start=4.0, step=0.5)),
        SimpleNamespace(text=" again fourth", start=5.2, end=6.0, words=[]),
        _seg(_timed("fifth", "line", start=7.0, step=0.5)),
        _seg(_timed("Free", "your", "mind", start=10.0)),
        _seg(_timed("while", "there's", "time", start=14.0)),
        _seg(_timed("Free", "your", "head", start=18.0)),
        _seg(_timed("Don't", "be", "led!", start=22.0)),
    ]
    return doc, raw


def _dump(result) -> str:
    return json.dumps(
        {
            "type": type(result).__name__,
            "result": dataclasses.asdict(result),
        },
        sort_keys=True,
        indent=1,
    )


def test_an_alignment_without_punctuation_only_tokens_is_byte_identical_to_before(tmp_path):
    """The golden was written by the code as it stood before #130 (commit
    c5fc021). If this fails, something other than punctuation-only tokens
    changed how words map back to lyrics."""
    doc, raw = _no_punctuation_case()

    result = _align(tmp_path, doc, raw)

    assert _dump(result) == GOLDEN.read_text(encoding="utf-8")


def test_a_lyric_word_the_aligner_splits_in_two_is_timed_by_both_halves(tmp_path):
    doc = parse_lyrics_text(_BLOCK.format(dash="-"), CAST, DEFAULT_LEAD)
    raw = _block_raw("-")
    raw[-1] = _seg(
        [_w(" - Don", 15.0, 15.5), _w("'t", 15.5, 16.0)] + _timed("be", "led!", start=16.0)
    )

    result = _align(tmp_path, doc, raw)

    depression = {s.text: s for s in result.concurrent_segments}[
        "lifting off the old depression"
    ].words[4]
    assert depression.start + (depression.end - depression.start) / 3 == pytest.approx(15.0)
    assert result.segments[-1].characters == ("Dianne", "Marcus")


def test_aligned_words_that_do_not_spell_the_lyrics_fall_back_to_position_and_say_so(
    tmp_path, caplog
):
    doc = parse_lyrics_text("[Dianne]\none two\n[Marcus]\nthree four\n", CAST, DEFAULT_LEAD)
    raw = [_seg(_timed("one", "TOO", start=0.0)), _seg(_timed("three", "four", start=3.0))]

    with caplog.at_level("WARNING", logger="music_video_maker.alignment"):
        result = _align(tmp_path, doc, raw)

    assert [s.characters for s in result.segments] == [("Dianne",), ("Marcus",)]
    assert "do not spell the lyric text" in caplog.text
