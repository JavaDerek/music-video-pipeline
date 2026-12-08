"""Issue #104 (b): under ``strict_alignment`` (only), a sung segment with at
least half its words under the 0.35 floor refuses before any GPU work, naming
the segment. An ``[[alignment_override]]`` covering it lifts the refusal; default
runs keep the (a) warning. All fixtures are synthetic."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from music_video_maker import cli
from music_video_maker.alignment_quality import (
    AlignmentQualityReport,
    LowConfidenceWord,
    UnverifiedTimingError,
    raise_if_unverified_timing,
    unverified_segments,
)
from music_video_maker.contracts import AlignedSegment, AlignmentOverride
from tests.test_cli import Rig


def _seg(index: int, start: float, end: float, text: str) -> AlignedSegment:
    return AlignedSegment(index=index, text=text, start=start, end=end)


def _w(seg: int, p: float, t: float = 0.0) -> LowConfidenceWord:
    return LowConfidenceWord(segment_index=seg, word="x", start=t, end=t + 0.1, probability=p)


def _report(*words: LowConfidenceWord) -> AlignmentQualityReport:
    return AlignmentQualityReport(word_confidences=tuple(words))


SEGS = [_seg(0, 0.0, 4.0, "alpha beta gamma delta"), _seg(1, 5.0, 9.0, "one two")]
BAD0 = _report(_w(0, 0.1), _w(0, 0.2), _w(0, 0.9), _w(0, 0.9), _w(1, 0.9), _w(1, 0.9))


def test_half_low_segment_is_returned_with_counts():
    found = unverified_segments(SEGS, BAD0)
    assert [(s.segment_index, s.low_word_count, s.word_count) for s in found] == [(0, 2, 4)]


def test_below_half_is_not_flagged():
    report = _report(_w(0, 0.1), _w(0, 0.9), _w(0, 0.9), _w(0, 0.9))
    assert unverified_segments(SEGS, report) == []


def test_non_strict_never_raises():
    raise_if_unverified_timing(SEGS, BAD0, strict=False)


def test_strict_refusal_names_the_segment_floor_and_the_remedy():
    with pytest.raises(UnverifiedTimingError) as err:
        raise_if_unverified_timing(SEGS, BAD0, strict=True)
    msg = str(err.value)
    assert "segment 0" in msg and "0.00-4.00s" in msg
    assert "alpha beta gamma delta" in msg
    assert "0.35" in msg
    assert "override_proposals --config" in msg
    assert "[[alignment_override]]" in msg
    assert "segment 1" not in msg


def test_a_pinned_segment_does_not_refuse():
    raise_if_unverified_timing(SEGS, BAD0, strict=True, pinned_segments={0})


def test_a_pin_on_another_segment_does_not_help():
    with pytest.raises(UnverifiedTimingError):
        raise_if_unverified_timing(SEGS, BAD0, strict=True, pinned_segments={1})


# --- wired through the pipeline -------------------------------------------


def _rig(tmp_path: Path, *, strict: bool, overrides=()) -> Rig:
    rig = Rig(tmp_path)
    raw = rig.align_model._raw_result
    # Segment 1: every word at 0.05 (well under the floor). Others confident.
    for i, seg in enumerate(raw.segments):
        for word in seg.words:
            word.probability = 0.05 if i == 1 else 0.95
    rig.config = replace(rig.config, strict_alignment=strict, alignment_overrides=overrides)
    return rig


def _prepare(rig: Rig, tmp_path: Path):
    return cli.prepare_shot_plan(
        rig.config, tmp_path / "plan.toml", source="run.toml",
        generated_at="2026-08-12", align_model=rig.align_model,
    )


def test_prepare_refuses_in_strict_mode_and_writes_nothing(tmp_path: Path):
    rig = _rig(tmp_path, strict=True)
    with pytest.raises(UnverifiedTimingError, match="segment 1"):
        _prepare(rig, tmp_path)
    assert not (tmp_path / "plan.toml").exists()


def test_run_pipeline_refuses_before_any_comfyui_work(tmp_path: Path):
    rig = _rig(tmp_path, strict=True)
    with pytest.raises(UnverifiedTimingError):
        rig.run([])


def test_default_run_keeps_the_warning_and_does_not_refuse(tmp_path: Path, caplog):
    rig = _rig(tmp_path, strict=False)
    with caplog.at_level("WARNING"):
        _prepare(rig, tmp_path)
    assert "timing unverified" in caplog.text
    assert (tmp_path / "plan.toml").exists()


def test_override_covering_the_segment_lifts_the_strict_refusal(tmp_path: Path):
    ov = (AlignmentOverride(segment_index=1, start=8.0, end=12.5, reason="test: listened"),)
    rig = _rig(tmp_path, strict=True, overrides=ov)
    _prepare(rig, tmp_path)
    assert (tmp_path / "plan.toml").exists()
