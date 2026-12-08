"""Spine line starts refined to the loudness onset (issue #129).

On a real duet the aligner gave the first word of three of a
``[simultaneously]`` spine's four lines a start glued to the previous word's
end: it absorbed the held note and the breath before it, and so read
~1.6-1.75 s early. The word's *end* was right. The opt-in refinement looks
only inside ``[previous word's end, this word's end]`` -- so it cannot move a
line across another -- for the deepest dip followed by a clear rise, and moves
that line's first word (never any other word) to the rise.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from music_video_maker import spine_onsets
from music_video_maker.alignment import align
from music_video_maker.lyrics import parse_lyrics_text
from tests.harness.factories import make_cast_dict, write_silent_wav

CAST = make_cast_dict()
HOP = spine_onsets.FRAME_HOP

LYRICS = """\
A line before the block
[simultaneously]
  [Marcus]
  Free your mind
  while there's time
  [Dianne]
  if there's a time for confession
  all I've done
[/simultaneously]
And a line after
"""


# -- the pure onset finder ---------------------------------------------------- #


def _frames(levels: list[tuple[float, int]]) -> list[float]:
    return [db for db, n in levels for _ in range(n)]


def _centre(k: int, window_start: float = 0.0) -> float:
    return window_start + k * HOP + HOP


def test_onset_is_the_rise_after_the_deepest_dip():
    frames = _frames([(-15.0, 50), (-40.0, 10), (-14.0, 40)])

    assert spine_onsets.find_line_onset(frames, 10.0) == pytest.approx(_centre(60, 10.0))


def test_a_dip_too_shallow_to_be_a_breath_gives_no_onset():
    frames = _frames([(-15.0, 50), (-22.0, 10), (-14.0, 40)])

    assert spine_onsets.find_line_onset(frames, 0.0) is None


def test_rise_threshold_is_configurable():
    frames = _frames([(-15.0, 50), (-22.0, 10), (-14.0, 40)])

    assert spine_onsets.find_line_onset(frames, 0.0, rise_db=6.0) == pytest.approx(_centre(60))


def test_too_few_frames_gives_no_onset():
    assert spine_onsets.find_line_onset([-40.0, -10.0], 0.0) is None


def test_a_dip_that_never_recovers_gives_no_onset():
    frames = _frames([(-15.0, 50), (-40.0, 50)])

    assert spine_onsets.find_line_onset(frames, 0.0) is None


# -- the ffmpeg-backed loudness reader ------------------------------------------ #


def test_loudness_reader_decodes_mono_pcm_into_frame_levels():
    import struct

    rate = spine_onsets.SAMPLE_RATE
    loud = [8000, -8000] * int(rate * 0.1 / 2)
    quiet = [0] * int(rate * 0.1)
    pcm = struct.pack(f"<{len(loud) + len(quiet)}h", *(loud + quiet))
    calls = []

    def runner(args):
        calls.append(list(args))
        return SimpleNamespace(returncode=0, stdout=pcm, stderr=b"")

    frames = spine_onsets.read_loudness_db(Path("x.wav"), 1.0, 1.2, runner=runner)

    assert "-ss" in calls[0] and "1.000000" in calls[0]
    assert "-ac" in calls[0] and calls[0][calls[0].index("-ac") + 1] == "1"
    assert frames[0] == pytest.approx(20 * __import__("math").log10(8000 / 32768), abs=0.01)
    assert frames[-1] < -100
    # frames of 2*HOP every HOP across 0.2 s of audio
    assert len(frames) == int(round(0.2 / HOP)) - 1


def test_loudness_reader_failure_returns_nothing():
    def runner(_args):
        return SimpleNamespace(returncode=1, stdout=b"", stderr=b"boom")

    assert spine_onsets.read_loudness_db(Path("x.wav"), 0.0, 1.0, runner=runner) == []


# -- wired into align() ------------------------------------------------------ #


def _raw():
    # "while" absorbed the gap: it starts the instant "mind" ends (6.0) and
    # runs to 9.0, while the voice actually re-enters at 8.5.
    def seg(words):
        return SimpleNamespace(
            text=" ".join(w for w, _, _ in words),
            start=words[0][1],
            end=words[-1][2],
            words=[SimpleNamespace(word=w, start=s, end=e, probability=0.9) for w, s, e in words],
        )

    return SimpleNamespace(
        segments=[
            seg(
                [
                    ("A", 0.0, 0.5),
                    ("line", 0.5, 1.0),
                    ("before", 1.0, 1.5),
                    ("the", 1.5, 1.8),
                    ("block", 1.8, 2.5),
                ]
            ),
            seg(
                [
                    ("Free", 3.0, 3.5),
                    ("your", 3.5, 4.5),
                    ("mind", 4.5, 6.0),
                    ("while", 6.0, 9.0),
                    ("there's", 9.0, 9.5),
                    ("time", 9.5, 11.0),
                ]
            ),
            seg(
                [
                    ("And", 12.0, 12.5),
                    ("a", 12.5, 12.8),
                    ("line", 12.8, 13.2),
                    ("after", 13.2, 14.0),
                ]
            ),
        ],
        language="en",
    )


class _Reader:
    """Fake loudness: a dip ending at a known onset in every window asked."""

    def __init__(self, onsets: dict[float, float]):
        self.onsets = onsets  # window start -> absolute onset time
        self.calls: list[tuple[float, float]] = []

    def __call__(self, _path, start, end):
        self.calls.append((start, end))
        n = int(round((end - start) / HOP)) - 1
        onset = self.onsets.get(round(start, 3))
        if onset is None:
            return [-15.0] * n
        k = int(round((onset - start - HOP) / HOP))
        return [-15.0] * (k - 5) + [-45.0] * 5 + [-14.0] * (n - k)


def _align(tmp_path, reader=None, **kwargs):
    model = MagicMock()
    model.align.return_value = _raw()
    doc = parse_lyrics_text(LYRICS, CAST, "Dianne")
    audio = write_silent_wav(tmp_path / "master.wav", seconds=20.0)
    return align(audio, doc, model=model, loudness_reader=reader, **kwargs)


def _word(result, text):
    return next(w for s in result.segments for w in s.words if w.word == text)


def test_off_by_default_and_never_reads_audio(tmp_path):
    reader = _Reader({6.0: 8.5})
    plain = _align(tmp_path)
    with_reader = _align(tmp_path, reader=reader)

    assert with_reader == plain
    assert reader.calls == []


def test_spine_line_start_moves_to_the_onset_and_its_end_stays(tmp_path):
    reader = _Reader({6.0: 8.5})
    result = _align(tmp_path, reader=reader, refine_spine_onsets=True)

    word = _word(result, "while")
    assert word.start == pytest.approx(8.5)
    assert word.end == 9.0


def test_only_spine_lines_are_looked_at_and_within_their_bounds(tmp_path):
    reader = _Reader({})
    _align(tmp_path, reader=reader, refine_spine_onsets=True)

    # "Free" (window from "block"'s end to its own end) and "while" (from
    # "mind"'s end to its own end); never the lines outside the block.
    tol = spine_onsets.END_TOLERANCE
    assert reader.calls == [(2.5, pytest.approx(3.5 + tol)), (6.0, pytest.approx(9.0 + tol))]


def test_a_late_first_word_can_move_back_into_the_gap_before_it(tmp_path):
    reader = _Reader({2.5: 2.8})
    result = _align(tmp_path, reader=reader, refine_spine_onsets=True)

    free = _word(result, "Free")
    assert free.start == pytest.approx(2.8)
    # first word of its segment, so the segment starts there too
    segment = next(s for s in result.segments if s.words and s.words[0] is free)
    assert segment.start == pytest.approx(2.8)


def test_nothing_else_moves(tmp_path):
    plain = _align(tmp_path)
    refined = _align(tmp_path, reader=_Reader({6.0: 8.5, 2.5: 2.8}), refine_spine_onsets=True)

    changed = {
        a.word
        for sp, sr in zip(plain.segments, refined.segments, strict=True)
        for a, b in zip(sp.words, sr.words, strict=True)
        if a != b
    }
    assert changed == {"Free", "while"}
    assert [s.end for s in plain.segments] == [s.end for s in refined.segments]


def test_an_onset_just_past_the_word_end_keeps_the_word_one_frame_long(tmp_path):
    # the aligner put all of "while" (6.0-9.0) inside the gap; the voice
    # comes in at 9.04, just past its end
    result = _align(tmp_path, reader=_Reader({6.0: 9.04}), refine_spine_onsets=True)

    word = _word(result, "while")
    assert word.start == pytest.approx(9.0 - HOP)
    assert word.end == 9.0
    assert _word(result, "there's").start == 9.0


def test_no_clear_onset_leaves_the_word_alone(tmp_path):
    plain = _align(tmp_path)
    refined = _align(tmp_path, reader=_Reader({}), refine_spine_onsets=True)

    assert refined == plain


def test_counterpoint_is_derived_from_the_refined_spine(tmp_path):
    plain = _align(tmp_path)
    refined = _align(tmp_path, reader=_Reader({2.5: 2.8}), refine_spine_onsets=True)

    assert plain.concurrent_segments[0].start == 3.0
    assert refined.concurrent_segments[0].start == pytest.approx(2.8)


def test_refinement_is_logged(tmp_path, caplog):
    caplog.set_level("INFO", logger="music_video_maker.alignment")
    _align(tmp_path, reader=_Reader({6.0: 8.5}), refine_spine_onsets=True)

    assert any("while" in r.getMessage() and "8.50" in r.getMessage() for r in caplog.records)
