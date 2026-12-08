"""Call-and-response counterpoint placement (issue #129).

In a call-and-response section the second voice sings in the gaps of the
spine: each of its lines starts on the held last word of a spine line and runs
just past the start of the next spine phrase. Opt-in; the default placement
is the byte-identical #33 proportional rule, and explicit ``@on`` anchors win.
"""

from __future__ import annotations

import logging
import re
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from music_video_maker.alignment import (
    CALL_RESPONSE_OVERLAP_SECONDS,
    COUNTERPOINT_PLACEMENTS,
    align,
)
from music_video_maker.lyrics import parse_lyrics_text
from tests.harness.factories import make_cast_dict, write_silent_wav

CAST = make_cast_dict()
LEAD = "Dianne"

BLOCK = """\
[Dianne] A line before the block
[simultaneously]
  [Dianne & Marcus]
  Free your mind
  while there's time
  Free your head
  Don't be led
  [Marcus]
  if there's a time for confession
  every word you ever said
  lifting off the old depression
  nothing more is left to say
[/simultaneously]
{after}"""


def _segment(text, start, end):
    words = text.split()
    span = (end - start) / len(words)
    return SimpleNamespace(
        text=text, start=start, end=end,
        words=[SimpleNamespace(word=w, start=start + i * span, end=start + (i + 1) * span,
                               probability=0.99) for i, w in enumerate(words)],
    )


def _raw(with_after=True):
    segs = [
        _segment("A line before the block", 0.0, 2.0),
        _segment("Free your mind", 3.0, 6.0),
        _segment("while there's time", 7.0, 10.0),
        _segment("Free your head", 11.0, 14.0),
        _segment("Don't be led", 15.0, 18.0),
    ]
    if with_after:
        segs.append(_segment("A line after the block", 21.0, 24.0))
    return SimpleNamespace(segments=segs, language="en")


def _doc(after="[Dianne] A line after the block\n"):
    return parse_lyrics_text(BLOCK.format(after=after), CAST, LEAD)


def _align(tmp_path, doc=None, raw=None, seconds=30.0, **kwargs):
    model = MagicMock()
    model.align.return_value = raw or _raw()
    audio = write_silent_wav(tmp_path / "master.wav", seconds=seconds)
    return align(audio, doc or _doc(), model=model, **kwargs)


def _lines(result):
    return [(round(s.start, 6), round(s.end, 6)) for s in result.concurrent_segments]


def test_default_is_proportional_and_unchanged_by_the_option_existing(tmp_path):
    default = _align(tmp_path)
    explicit = _align(tmp_path, counterpoint_placement="proportional")
    assert [s.placement for s in default.concurrent_segments] == ["proportional"] * 4
    assert [(s.start, s.end) for s in default.concurrent_segments] == [
        (s.start, s.end) for s in explicit.concurrent_segments
    ]


def test_options_are_the_two_modes():
    assert COUNTERPOINT_PLACEMENTS == ("proportional", "call-and-response")


def test_unknown_mode_is_refused(tmp_path):
    with pytest.raises(ValueError, match="counterpoint_placement"):
        _align(tmp_path, counterpoint_placement="sideways")


def test_each_line_starts_on_the_last_word_of_its_spine_line(tmp_path):
    result = _align(tmp_path, counterpoint_placement="call-and-response")
    # last words of the four spine lines start at 5, 9, 13, 17
    assert [round(s.start, 6) for s in result.concurrent_segments] == [5.0, 9.0, 13.0, 17.0]


def test_each_line_ends_just_past_the_next_spine_phrase_start(tmp_path):
    result = _align(tmp_path, counterpoint_placement="call-and-response")
    o = CALL_RESPONSE_OVERLAP_SECONDS
    assert [round(s.end, 6) for s in result.concurrent_segments[:3]] == [
        round(7.0 + o, 6), round(11.0 + o, 6), round(15.0 + o, 6)]


def test_the_last_line_ends_just_past_the_next_spine_line_after_the_block(tmp_path):
    result = _align(tmp_path, counterpoint_placement="call-and-response")
    assert result.concurrent_segments[-1].end == pytest.approx(21.0 + CALL_RESPONSE_OVERLAP_SECONDS)


def test_with_nothing_after_the_block_the_last_line_runs_past_the_spine_end(tmp_path):
    result = _align(tmp_path, _doc(after=""), _raw(with_after=False),
                    counterpoint_placement="call-and-response")
    assert result.concurrent_segments[-1].end == pytest.approx(18.0 + CALL_RESPONSE_OVERLAP_SECONDS)


def test_words_share_their_line_evenly(tmp_path):
    result = _align(tmp_path, counterpoint_placement="call-and-response")
    seg = result.concurrent_segments[1]  # "every word you ever said": 5 words
    width = (seg.end - seg.start) / 5
    assert [w.start for w in seg.words] == pytest.approx([seg.start + i * width for i in range(5)])
    assert seg.words[-1].end == pytest.approx(seg.end)


def test_segments_say_how_they_were_placed(tmp_path):
    result = _align(tmp_path, counterpoint_placement="call-and-response")
    assert {s.placement for s in result.concurrent_segments} == {"call-and-response"}
    assert {s.anchor_count for s in result.concurrent_segments} == {0}


def test_the_spine_is_untouched(tmp_path):
    base = _align(tmp_path)
    cr = _align(tmp_path, counterpoint_placement="call-and-response")
    assert [(s.start, s.end) for s in base.segments] == [(s.start, s.end) for s in cr.segments]


def test_lines_end_before_the_next_counter_line_starts(tmp_path):
    # A spine line so short that "start of next phrase + overlap" would pass
    # the next counter line's start: the strand never overlaps itself.
    raw = _raw()
    raw.segments[2] = _segment("while there's time", 7.0, 8.0)
    raw.segments[3] = _segment("Free your head", 8.1, 9.3)
    result = _align(tmp_path, raw=raw, counterpoint_placement="call-and-response")
    segs = result.concurrent_segments
    for a, b in zip(segs, segs[1:], strict=False):
        assert a.end <= b.start + 1e-9


def test_the_tail_is_clamped_to_the_track(tmp_path):
    result = _align(tmp_path, _doc(after=""), _raw(with_after=False), seconds=18.2,
                    counterpoint_placement="call-and-response")
    assert result.concurrent_segments[-1].end <= 18.2 + 1e-6


def test_explicit_anchors_win(tmp_path):
    text = BLOCK.format(after="").replace(
        "while there's time", 'while there\'s time  @on Marcus "con|[fess]|ion"')
    doc = parse_lyrics_text(text, CAST, LEAD)
    anchored = _align(tmp_path, doc, _raw(with_after=False))
    cr = _align(tmp_path, doc, _raw(with_after=False), counterpoint_placement="call-and-response")
    assert {s.placement for s in cr.concurrent_segments} == {"anchored"}
    assert _lines(cr) == _lines(anchored)


def test_a_count_mismatch_falls_back_with_a_warning(tmp_path, caplog):
    text = BLOCK.format(after="").replace("  nothing more is left to say\n", "")
    doc = parse_lyrics_text(text, CAST, LEAD)
    with caplog.at_level(logging.WARNING):
        result = _align(tmp_path, doc, _raw(with_after=False),
                        counterpoint_placement="call-and-response")
    assert {s.placement for s in result.concurrent_segments} == {"proportional"}
    assert re.search(r"call-and-response.*proportional", caplog.text, re.S)


def test_a_file_without_counterpoint_is_unaffected(tmp_path):
    doc = parse_lyrics_text("[Dianne] one two three\n", CAST, LEAD)
    raw = SimpleNamespace(segments=[_segment("one two three", 1.0, 3.0)], language="en")
    result = _align(tmp_path, doc, raw, counterpoint_placement="call-and-response")
    assert result.segments[0].start == 1.0


def test_a_trailing_dash_is_not_the_held_word(tmp_path):
    # "Free your head -": the dash is a lyric word the aligner never timed
    # (it rides with the next word); the line's last *timed* word is "head".
    text = BLOCK.format(after="").replace("  Free your head\n", "  Free your head -\n")
    doc = parse_lyrics_text(text, CAST, LEAD)
    raw = _raw(with_after=False)
    raw.segments[3] = _segment("Free your head", 11.0, 14.0)
    raw.segments[4] = _segment("- Don't be led", 15.0, 18.0)
    result = _align(tmp_path, doc, raw, counterpoint_placement="call-and-response")
    assert {s.placement for s in result.concurrent_segments} == {"call-and-response"}
    assert result.concurrent_segments[2].start == pytest.approx(13.0)
