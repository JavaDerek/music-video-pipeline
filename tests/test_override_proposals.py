"""Proposed [[alignment_override]] spans from vocal energy (#104 c).

'life forevermore' desynced at 7:19 in two renders while the aligner's own report flagged it
("won" at 0.02). The existing fix is an [[alignment_override]] once someone knows the right
times, and on 2026-10-07 those times were estimated by hand from singing-band energy. This
proposes them the same way, bounded by the confident segments either side, for a person to
listen to before pasting. Nothing is applied automatically.
"""

from __future__ import annotations

import array
import math

import pytest

from music_video_maker import override_proposals as op
from music_video_maker.alignment_quality import AlignmentQualityReport, LowConfidenceWord
from music_video_maker.contracts import AlignedSegment, AlignmentResult, WordTiming
from music_video_maker.voicing import PcmAudio

RATE = 16000


def _toml_loads(text: str) -> dict:
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        import tomli as tomllib
    return tomllib.loads(text)


def _audio(seconds: float, voiced: list[tuple[float, float, float]]) -> PcmAudio:
    """Near-silence with tone bursts ``(start, end, amplitude)``."""
    samples = array.array("h", [3] * int(seconds * RATE))   # a -80 dBFS floor, not digital zero
    for start, end, amp in voiced:
        for i in range(int(start * RATE), int(end * RATE)):
            samples[i] = int(amp * math.sin(2 * math.pi * 220 * i / RATE))
    return PcmAudio(samples, RATE)


def _segment(index, text, start, end):
    words = text.split()
    step = (end - start) / len(words)
    return AlignedSegment(index, text, start, end, tuple(
        WordTiming(w, start + k * step, start + (k + 1) * step) for k, w in enumerate(words)))


def _report(alignment, probabilities):
    out = []
    for seg in alignment.segments:
        for w in seg.words:
            out.append(LowConfidenceWord(seg.index, w.word, w.start, w.end,
                                         probabilities.get(seg.index, 0.9)))
    return AlignmentQualityReport(word_confidences=tuple(out))


def _song():
    # The aligner put segment 1 at 9.0-11.0; the voice is really at 12.0-15.5.
    alignment = AlignmentResult((
        _segment(0, "we climbed the mountain", 1.0, 4.0),
        _segment(1, "life forevermore he won", 9.0, 11.0),
        _segment(2, "the final battle", 18.0, 21.0),
    ), 24.0)
    audio = _audio(24.0, [(1.0, 4.0, 8000), (12.0, 15.5, 8000), (18.0, 21.0, 8000)])
    return alignment, audio


def test_a_low_confidence_segment_gets_the_voiced_span_between_its_neighbours():
    alignment, audio = _song()
    (p,) = op.propose(alignment, _report(alignment, {1: 0.05}), audio)
    assert p.segment_index == 1
    assert p.start == pytest.approx(12.0, abs=0.06)
    assert p.end == pytest.approx(15.5, abs=0.06)
    assert (p.placed_start, p.placed_end) == (9.0, 11.0)
    assert (p.bound_start, p.bound_end) == (4.0, 18.0)


def test_confident_segments_get_nothing():
    alignment, audio = _song()
    assert op.propose(alignment, _report(alignment, {}), audio) == []


def test_a_segment_with_no_voice_between_its_neighbours_is_reported_not_invented():
    alignment, _ = _song()
    audio = _audio(24.0, [(1.0, 4.0, 8000), (18.0, 21.0, 8000)])
    (p,) = op.propose(alignment, _report(alignment, {1: 0.05}), audio)
    assert p.start is None and "no voice" in p.note


def test_consecutive_unverified_segments_are_reported_as_a_run_never_split_by_guess():
    alignment, audio = _song()
    (p,) = op.propose(alignment, _report(alignment, {1: 0.05, 2: 0.05}), audio)
    assert p.segment_index is None and p.run == (1, 2)
    assert p.start is None and "2 consecutive" in p.note


def test_toml_is_pasteable_and_says_to_listen_first():
    alignment, audio = _song()
    text = op.to_toml(op.propose(alignment, _report(alignment, {1: 0.05}), audio))
    (table,) = _toml_loads(text)["alignment_override"]
    assert table["segment_index"] == 1
    assert table["start"] == pytest.approx(12.0, abs=0.06)
    assert "listen" in table["reason"].lower()
    assert "# placed 9.000-11.000" in text


def test_a_run_appears_in_the_toml_only_as_a_comment():
    alignment, audio = _song()
    text = op.to_toml(op.propose(alignment, _report(alignment, {1: 0.05, 2: 0.05}), audio))
    assert "alignment_override" not in _toml_loads(text)
    assert "segments 1-2" in text
