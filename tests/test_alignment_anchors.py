"""Anchored counterpoint placement (issue #129).

Without anchors a counterpoint stream inherits its spine's span and spreads
its words evenly across it (#33). With interleave anchors, each anchor pins a
point of the stream (a word, or a syllable inside one) to a time read off the
*aligned spine*, and the stream is placed piecewise between those pins. The
times are still derived by arithmetic, never measured, and the result says so.
"""

from __future__ import annotations

import dataclasses
import logging
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from music_video_maker.alignment import align
from music_video_maker.lyrics import parse_lyrics, parse_lyrics_text
from tests.harness.factories import make_cast_dict, write_silent_wav

CAST = make_cast_dict()
DEFAULT_LEAD = "Dianne"
FIXTURE = Path(__file__).parent / "fixtures" / "lyrics" / "simultaneously_anchors.txt"


def _segment(text: str, start: float, end: float) -> SimpleNamespace:
    words = text.split()
    span = (end - start) / len(words)
    return SimpleNamespace(
        text=text,
        start=start,
        end=end,
        words=[
            SimpleNamespace(word=w, start=start + i * span, end=start + (i + 1) * span,
                            probability=0.99)
            for i, w in enumerate(words)
        ],
    )


def _fixture_raw() -> SimpleNamespace:
    # Spine phrases one "bar" apart: 3, 7, 11, 15 s, each three words over 3 s.
    return SimpleNamespace(
        segments=[
            _segment("A line before the block", 0.0, 2.0),
            _segment("Free your mind", 3.0, 6.0),
            _segment("while there's time", 7.0, 10.0),
            _segment("Free your head", 11.0, 14.0),
            _segment("Don't be led", 15.0, 18.0),
        ],
        language="en",
    )


def _align(tmp_path, doc, raw=None, seconds=30.0, **kwargs):
    model = MagicMock()
    model.align.return_value = raw or _fixture_raw()
    audio = write_silent_wav(tmp_path / "master.wav", seconds=seconds)
    return align(audio, doc, model=model, **kwargs)


def _fixture_doc():
    return parse_lyrics(FIXTURE, CAST, DEFAULT_LEAD)


def _fixture_doc_without_anchors():
    text = re.sub(r"\s+@on.*", "", FIXTURE.read_text(encoding="utf-8"))
    return parse_lyrics_text(text, CAST, DEFAULT_LEAD)


def _starts(result):
    return [s.start for s in result.concurrent_segments]


# -- no anchors: exactly the #33 placement ----------------------------------- #


def test_without_anchors_placement_is_exactly_the_proportional_rule(tmp_path):
    result = _align(tmp_path, _fixture_doc_without_anchors())

    # The #33 arithmetic, written out with the same float operations so this
    # pins byte-identical output, not approximately-equal output.
    start, end, total = 3.0, 18.0, 22
    per_word = (end - start) / total
    cursor = 0
    for segment in result.concurrent_segments:
        n = len(segment.words)
        assert segment.start == start + cursor * per_word
        assert segment.end == start + (cursor + n) * per_word
        for offset, word in enumerate(segment.words):
            assert word.start == start + (cursor + offset) * per_word
            assert word.end == start + (cursor + offset + 1) * per_word
        cursor += n
        assert segment.placement == "proportional"
        assert segment.anchor_count == 0


def test_stream_with_its_anchors_removed_places_identically_to_a_file_without_them(tmp_path):
    anchored = _fixture_doc()
    stripped_stream = dataclasses.replace(anchored.counterpoint[0], anchors=())
    from_doc = _align(tmp_path, anchored.lines, counterpoint=(stripped_stream,))
    plain = _align(tmp_path, _fixture_doc_without_anchors())

    assert from_doc.concurrent_segments == plain.concurrent_segments


# -- spine lines anchored on counterpoint syllables ------------------------ #


def test_anchored_syllables_land_on_the_spine_line_starts(tmp_path):
    result = _align(tmp_path, _fixture_doc())
    first, second, third, fourth = result.concurrent_segments

    # "while there's time" starts (7.0 s) on the "fess" of "confession": one
    # third of the way into that word.
    confession = first.words[-1]
    assert confession.word == "confession"
    fess_onset = confession.start + (confession.end - confession.start) / 3
    assert fess_onset == pytest.approx(7.0)
    # "Free your head" (11.0 s) starts on "said".
    assert second.words[-1].word == "said"
    assert second.words[-1].start == pytest.approx(11.0)
    # "Don't be led" (15.0 s) starts on the "press" of "depression".
    depression = third.words[-1]
    assert depression.start + (depression.end - depression.start) / 3 == pytest.approx(15.0)


def test_words_between_anchors_are_spread_evenly_between_the_pins(tmp_path):
    result = _align(tmp_path, _fixture_doc())
    second = result.concurrent_segments[1]

    # Between the end of "confession" and the "said" pin (11.0 s), the four
    # words in between share the interval evenly.
    durations = [w.end - w.start for w in second.words[:-1]]
    assert durations == pytest.approx([(11.0 - second.start) / 4] * 4)
    assert second.words[-1].start == pytest.approx(11.0)


def test_a_word_holding_an_anchored_syllable_is_placed_at_one_rate(tmp_path):
    result = _align(tmp_path, _fixture_doc())
    confession = result.concurrent_segments[0].words[-1]

    # Interpolating straight through the "fess" pin would kink the middle of
    # the word. Instead the word keeps its duration under that provisional
    # placement (6.75 -> 7.5714 s, i.e. 0.8214 s) and is shifted so its
    # second syllable starts exactly on the pin.
    duration = (7 + (2 / 3) * (4 / (14 / 3))) - 6.75
    assert confession.end - confession.start == pytest.approx(duration)
    assert confession.start == pytest.approx(7.0 - duration / 3)


def test_line_starts_follow_the_pins(tmp_path):
    result = _align(tmp_path, _fixture_doc())

    confession = (7 + (2 / 3) * (4 / (14 / 3))) - 6.75
    assert _starts(result) == pytest.approx([3.0, 7.0 + 2 * confession / 3, 11.75, 15.5])


def test_before_the_first_anchor_the_stream_never_starts_before_its_spine(tmp_path):
    result = _align(tmp_path, _fixture_doc())
    # Extrapolating the first interval's rate back would start at ~2.43 s,
    # before the block's spine does; the spine's start is the floor.
    assert result.concurrent_segments[0].start == pytest.approx(3.0)


def test_after_the_last_anchor_the_stream_keeps_its_anchored_rate_past_the_spine(tmp_path):
    result = _align(tmp_path, _fixture_doc())
    last = result.concurrent_segments[-1]

    # The last interval runs 4 s per 5 1/3 words; the 6 2/3 words after the
    # "press" pin keep that rate rather than being squeezed into the 3 s of
    # spine that remain. A counter-line that outlasts the spine is the case
    # anchors exist for.
    assert last.end == pytest.approx(20.0)
    assert last.end > 18.0


def test_the_tail_is_clamped_to_the_end_of_the_track(tmp_path):
    result = _align(tmp_path, _fixture_doc(), seconds=19.0)
    assert result.concurrent_segments[-1].end == pytest.approx(19.0)


def test_anchored_segments_say_they_were_anchored(tmp_path):
    result = _align(tmp_path, _fixture_doc())

    assert {s.placement for s in result.concurrent_segments} == {"anchored"}
    assert {s.anchor_count for s in result.concurrent_segments} == {3}


def test_anchored_placement_is_logged_as_derived_not_measured(tmp_path, caplog):
    with caplog.at_level(logging.INFO, logger="music_video_maker.alignment"):
        _align(tmp_path, _fixture_doc())
    assert any(
        "3 interleave anchor" in r.message and "not measured" in r.message
        for r in caplog.records
    )


def test_anchor_text_never_reaches_the_model(tmp_path):
    model = MagicMock()
    model.align.return_value = _fixture_raw()
    audio = write_silent_wav(tmp_path / "master.wav", seconds=30.0)
    align(audio, _fixture_doc(), model=model)

    text_blob = model.align.call_args[0][1]
    assert "@on" not in text_blob and "fess" not in text_blob


# -- a counterpoint line anchored on a spine syllable ---------------------- #


def test_counterpoint_line_anchored_on_a_spine_syllable(tmp_path):
    doc = parse_lyrics_text(
        "[simultaneously]\n"
        "[Dianne & Marcus]\nFree your mind\nwhile there's time\n"
        '[Marcus]\nfirst under line\nsecond under line  @on Dianne & Marcus "ti|[me]"\n'
        "[/simultaneously]\n",
        CAST,
        DEFAULT_LEAD,
    )
    raw = SimpleNamespace(
        segments=[_segment("Free your mind", 0.0, 3.0), _segment("while there's time", 4.0, 7.0)],
        language="en",
    )
    result = _align(tmp_path, doc, raw=raw)
    first, second = result.concurrent_segments

    # "time" is 6.0 -> 7.0 s; its second syllable starts at 6.5 s.
    assert second.start == pytest.approx(6.5)
    assert first.start == pytest.approx(0.0)
    assert first.end == pytest.approx(6.5)
    # One pin: the head interval's rate carries on past it.
    assert second.end == pytest.approx(6.5 + 3 * (6.5 / 3))
    assert second.anchor_count == 1


# -- anchors that cannot be honoured fall back, loudly --------------------- #


def test_anchors_that_contradict_the_aligned_spine_fall_back_to_proportional(tmp_path, caplog):
    doc = _fixture_doc()
    stream = doc.counterpoint[0]
    # Swap two anchors' spine lines: the later stream word now pins earlier.
    a, b, c = stream.anchors
    crossed = (
        dataclasses.replace(a, spine_line_index=b.spine_line_index),
        dataclasses.replace(b, spine_line_index=a.spine_line_index),
        c,
    )
    crossed_stream = dataclasses.replace(stream, anchors=crossed)
    with caplog.at_level(logging.WARNING, logger="music_video_maker.alignment"):
        result = _align(tmp_path, doc.lines, counterpoint=(crossed_stream,))
    plain = _align(tmp_path, _fixture_doc_without_anchors())

    assert result.concurrent_segments == plain.concurrent_segments
    assert any("anchor" in r.message and "proportional" in r.message for r in caplog.records)


def test_an_anchor_whose_spine_word_has_no_timing_is_dropped_not_guessed(tmp_path, caplog):
    raw = _fixture_raw()
    # "Free your head" comes back with no word timings at all.
    raw.segments[3] = SimpleNamespace(text="Free your head", start=11.0, end=14.0, words=[])
    with caplog.at_level(logging.WARNING, logger="music_video_maker.alignment"):
        result = _align(tmp_path, _fixture_doc(), raw=raw)

    assert {s.anchor_count for s in result.concurrent_segments} == {2}
    assert any("no aligned timing" in r.message for r in caplog.records)


def test_an_anchor_leaving_no_room_before_it_falls_back(tmp_path, caplog):
    # The second under line is pinned to the spine's very first word, so the
    # three words before it would have no time at all.
    doc = parse_lyrics_text(
        "[simultaneously]\n"
        "[Dianne & Marcus]\nFree your mind\nwhile there's time\n"
        '[Marcus]\nfirst under line\nsecond under line  @on Dianne & Marcus "Free"#1\n'
        "[/simultaneously]\n",
        CAST,
        DEFAULT_LEAD,
    )
    raw = SimpleNamespace(
        segments=[_segment("Free your mind", 0.0, 3.0), _segment("while there's time", 4.0, 7.0)],
        language="en",
    )
    with caplog.at_level(logging.WARNING, logger="music_video_maker.alignment"):
        result = _align(tmp_path, doc, raw=raw)

    assert {s.placement for s in result.concurrent_segments} == {"proportional"}
    assert any("no later than the spine's start" in r.message for r in caplog.records)
