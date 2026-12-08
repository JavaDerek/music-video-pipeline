"""Tests for Stage 2a temporal audio slicing (issue #4) and H3 frame-grid
quantization (issue #20).

WAV-only, stdlib-``wave``-synthesized fixtures via ``tests/harness/factories``
-- no ffmpeg required (pydub's wav path uses the stdlib ``wave`` module for
both read and write, never shelling out). Any genuinely ffmpeg-dependent test
must be marked ``@pytest.mark.integration``; there are none here.

A note on fixture reuse: several of ``tests/harness/factories``'s shared
alignment fixtures (``make_alignment_result_normal_song``,
``make_alignment_result_short_segments``) were built for the *pre-#20* 4-15s
window and deliberately include segments in the 4-5.17s band that is now
below H3's trained floor. Their behavior under the new, higher minimum is
still exercised below (merging is still correct, just merges more
aggressively), but tests that need a segment to land *cleanly* inside the
trained window without merging use small local alignments built directly
with ``make_aligned_segment``, since 5.17-15.08s is a narrower band than the
shared fixtures were designed around.
"""

from __future__ import annotations

import dataclasses
import logging
import re
import wave
from pathlib import Path

import pytest

import music_video_maker.slicing as slicing_module
from music_video_maker import hardware
from music_video_maker.contracts import (
    AlignedSegment,
    AlignmentResult,
    AudioChunk,
    HardwareProfile,
    WordTiming,
)
from music_video_maker.shot_plan import ShotLength
from music_video_maker.slicing import slice_audio, timeline_track_drift_seconds
from tests.harness.factories import (
    make_aligned_segment,
    make_alignment_result_long_segment,
    make_alignment_result_normal_song,
    make_alignment_result_short_segments,
    make_alignment_result_with_gaps,
    write_silent_wav,
)

DEFAULT_HARDWARE = hardware.PROFILE_RTX_4090_24GB
"""The real doris profile: min/max already pinned exactly to H3's trained
frame range (issue #20), so using it here (rather than a bare
``HardwareProfile(...)`` with contracts' pre-#20 defaults) means these tests
exercise the window slice_audio actually ships with, with no clamp warnings
as noise. Tests that specifically want to exercise clamping build their own
out-of-range ``HardwareProfile`` -- see the "clamping" section below.
"""

GRID = DEFAULT_HARDWARE.frame_grid
_EPS = 1e-6


def _wav_duration_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        return wf.getnframes() / wf.getframerate()


def _assert_timeline_sane(chunks: tuple[AudioChunk, ...]) -> None:
    """Chronological, non-overlapping, monotonically increasing chunk ids."""
    prev_end = None
    for i, chunk in enumerate(chunks):
        assert chunk.chunk_id == i
        assert chunk.end > chunk.start
        if prev_end is not None:
            assert chunk.start >= prev_end - _EPS
        prev_end = chunk.end


def _assert_frame_grid_exact(chunks: tuple[AudioChunk, ...]) -> None:
    """Every chunk's frame_count is a valid H3 grid point in the trained
    range, and its duration matches that frame_count exactly (issue #20's
    core acceptance criterion: nothing left for a later stage to round)."""
    for chunk in chunks:
        assert chunk.frame_count is not None
        assert GRID.is_valid(chunk.frame_count)
        assert GRID.trained_min_frames <= chunk.frame_count <= GRID.trained_max_frames
        assert chunk.duration == pytest.approx(GRID.frames_to_seconds(chunk.frame_count), abs=1e-6)


# --------------------------------------------------------------------------- #
# Well-behaved input: one chunk per segment, no merge/pad/split needed
# --------------------------------------------------------------------------- #


def test_normal_song_produces_one_chunk_per_segment(tmp_path):
    # Under the raised #20 minimum, two of this fixture's four segments
    # (4.8s, 5.0s) are themselves below the 5.167s trained floor and get
    # padded -- so this now checks coverage/ordering rather than an exact
    # start/end match against the untouched segment timestamps.
    alignment = make_alignment_result_normal_song()
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)
    chunks_dir = tmp_path / "chunks"

    chunks = slice_audio(master, alignment, DEFAULT_HARDWARE, chunks_dir)

    assert len(chunks) == len(alignment.segments)
    _assert_timeline_sane(chunks)
    _assert_frame_grid_exact(chunks)
    for chunk, seg in zip(chunks, alignment.segments, strict=True):
        # Padding only ever extends forward from a segment's own start.
        assert chunk.start == pytest.approx(seg.start)
        # Content is never dropped: the chunk always covers at least the
        # original segment's span, though quantization may extend past it.
        assert chunk.end >= seg.end - _EPS
        assert chunk.source_segment_indices == (seg.index,)
        assert chunk.is_split_continuation is False
        assert chunk.character == seg.character
        assert chunk.audio_file.exists()
        assert chunk.audio_file.name == f"chunk_{chunk.chunk_id:03d}.wav"


def test_exported_wav_duration_matches_chunk_duration(tmp_path):
    alignment = make_alignment_result_normal_song()
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)
    chunks = slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")

    for chunk in chunks:
        exported_seconds = _wav_duration_seconds(chunk.audio_file)
        assert exported_seconds == pytest.approx(chunk.duration, abs=0.02)


# --------------------------------------------------------------------------- #
# Minimum-duration enforcement: padding and merging
# --------------------------------------------------------------------------- #


def test_short_segments_are_padded_or_merged_to_minimum(tmp_path):
    alignment = make_alignment_result_short_segments()
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)
    chunks = slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")

    _assert_timeline_sane(chunks)
    _assert_frame_grid_exact(chunks)
    # Every chunk should meet the (grid-exact, >= trained floor) minimum,
    # *except possibly the very last* if the track itself runs out of room.
    for chunk in chunks[:-1]:
        assert chunk.duration >= DEFAULT_HARDWARE.min_chunk_seconds - _EPS

    # No audio content should be lost or duplicated: every source segment
    # index from the original alignment must be accounted for exactly once.
    covered = sorted(i for chunk in chunks for i in chunk.source_segment_indices)
    assert covered == [seg.index for seg in alignment.segments]


def test_merge_combines_source_segment_indices_and_text(tmp_path):
    alignment = make_alignment_result_short_segments()
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)
    chunks = slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")

    merged = [c for c in chunks if len(c.source_segment_indices) > 1]
    assert merged, "expected at least one merge among the sub-5.17s segments"
    for chunk in merged:
        # text should reflect all merged segments' words, in order
        expected_words = " ".join(
            alignment.segments[i].text for i in chunk.source_segment_indices
        )
        assert chunk.text == expected_words


def test_minimum_enforcement_never_produces_overlap(tmp_path):
    alignment = make_alignment_result_short_segments()
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)
    chunks = slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")
    _assert_timeline_sane(chunks)


def test_padding_extends_into_instrumental_gap_not_next_vocal(tmp_path):
    # Three segments spaced so the new (higher) minimum still leaves two
    # distinct groups: [0, 6.5) needs no help; [10.0, 10.8) is short and the
    # only room to pad into is the 20s gap before the *next* group -- which
    # must never be pushed past that next group's own vocal start.
    segments = (
        make_aligned_segment(0, "steady on the first line", 0.0, 6.5, "Dianne"),
        make_aligned_segment(1, "oh", 10.0, 10.8, "Dianne"),
        make_aligned_segment(2, "the second verse begins here now", 30.0, 36.0, "Dianne"),
    )
    alignment = AlignmentResult(segments=segments, track_duration=40.0)
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)
    chunks = slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")

    _assert_timeline_sane(chunks)
    _assert_frame_grid_exact(chunks)
    assert len(chunks) == 3
    for earlier, later in zip(chunks, chunks[1:], strict=False):
        assert earlier.end <= later.start + _EPS
    # The short middle chunk's padding must never reach into segment 2's
    # true vocal start (30.0s) -- there's ample instrumental room (20s+) so
    # it should land comfortably within the gap.
    assert chunks[1].end < 30.0


# --------------------------------------------------------------------------- #
# Maximum-duration enforcement: splitting
# --------------------------------------------------------------------------- #


def test_long_segment_is_split_into_multiple_chunks(tmp_path):
    alignment = make_alignment_result_long_segment()
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)
    chunks = slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")

    assert len(chunks) > 1
    _assert_timeline_sane(chunks)
    _assert_frame_grid_exact(chunks)


def test_split_pieces_marked_continuation_except_first(tmp_path):
    alignment = make_alignment_result_long_segment()
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)
    chunks = slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")

    assert chunks[0].is_split_continuation is False
    for chunk in chunks[1:]:
        assert chunk.is_split_continuation is True


def test_split_pieces_share_source_segment_index_and_are_contiguous(tmp_path):
    alignment = make_alignment_result_long_segment()
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)
    chunks = slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")

    original = alignment.segments[0]
    for chunk in chunks:
        assert chunk.source_segment_indices == (original.index,)

    assert chunks[0].start == pytest.approx(original.start)
    for earlier, later in zip(chunks, chunks[1:], strict=False):
        assert earlier.end == pytest.approx(later.start)


def test_split_pieces_never_shrink_below_their_raw_share_and_cover_all_content(tmp_path):
    # issue #20: split pieces round UP (never nearest/down) because there is
    # no instrumental padding *within* a continuous vocal run to shrink
    # into. The whole original span must still be fully covered -- the last
    # piece's end may run slightly past the original segment's end (grid
    # rounding absorbed as trailing padding into the gap that follows), but
    # never short of it.
    alignment = make_alignment_result_long_segment()
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)
    chunks = slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")

    original = alignment.segments[0]
    assert chunks[-1].end >= original.end - _EPS
    assert chunks[-1].end <= alignment.track_duration + _EPS
    total = sum(c.duration for c in chunks)
    assert total >= original.duration - _EPS
    # The overshoot from grid-rounding every piece up is bounded: at most
    # one grid step (~0.708s) of slack per piece.
    assert total - original.duration < len(chunks) * (GRID.step_frames / GRID.fps) + _EPS


def test_each_individual_split_piece_never_shrinks_below_its_own_raw_share(tmp_path):
    # Stronger than the aggregate coverage check above: EVERY split piece,
    # not just the group as a whole, must round up from its own raw
    # geometric share (7.6s here) -- rounding an *interior* piece down would
    # silently reassign real audio to its neighbor with no record of it
    # (see _split_for_maximum's docstring for why quantize_up, not
    # quantize_nearest, is used for every split piece).
    segments = (
        make_aligned_segment(
            0, "a very long single vocal line spanning many words indeed yes", 0.0, 15.2, "Dianne"
        ),
    )
    alignment = AlignmentResult(segments=segments, track_duration=20.0)
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)
    chunks = slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")

    assert len(chunks) == 2
    raw_share = 15.2 / 2
    assert chunks[0].duration >= raw_share - _EPS
    assert chunks[0].frame_count == 192  # 8.0s -- rounds UP from 7.6s, not down to 175 (7.29s)


# --------------------------------------------------------------------------- #
# issue #70: interior split boundaries prefer the nearer segment edge over a
# purely geometric cut point, so a sung phrase isn't split mid-utterance.
#
# Before this fix, pass 2 (`_split_for_maximum`) divided an over-long group
# into geometrically equal pieces with no regard for where the group's own
# member segments started and ended. On "Deathless" that put 26 of 80 chunk
# boundaries strictly inside an aligned vocal segment -- cutting the phrase
# mid-word and rendering the two halves as independent shots, with no error
# anywhere: every chunk is individually valid, the timeline is contiguous,
# every fingerprint matches, and the defect exists only in the assembled
# video's lip-sync.
#
# The first three tests exercise `_split_for_maximum` directly (white-box,
# like the ChunkFrameMismatchError tests above) with hand-built `_Group`s so
# the exact percentage-through-the-segment a boundary lands at can be
# controlled precisely -- through the full `slice_audio` pipeline, grid
# quantization cascades (and pass 1's own merge geometry -- see the
# integration test at the end of this section) make hitting a specific
# percentage by construction impractical. A `_Group` built this way is still
# a fully legitimate input to `_split_for_maximum`, whose contract only cares
# about `start`/`end`/`members`, never how the group was assembled.
# --------------------------------------------------------------------------- #


def test_boundary_shallow_into_a_segment_snaps_to_its_start(tmp_path, caplog):
    """The 7:57 lag from the issue: a boundary landing just 15% into a
    segment snaps backward to that segment's start instead, landing the cut
    in the instrumental gap before it rather than mid-phrase.

    ``member1``'s start is deliberately grid-exact (226 frames = 9.41666s)
    so the snap lands with zero grid-rounding residue -- see
    ``_quantize_split_end``'s ceil-based rounding, which this sidesteps by
    construction so the "clean escape" case is unambiguous. The
    duration-window-refusal and floor-clamp-residue cases are covered by the
    dedicated tests below and by the end-to-end integration test.
    """
    member1_start = 226 / 24  # 9.41666...s, exactly grid frame 226
    member0 = make_aligned_segment(0, "everything before it", 0.0, 9.0, "Dianne")
    member1 = make_aligned_segment(
        1, "the war.", member1_start, member1_start + 35 / 9, "Dianne"
    )
    group = slicing_module._Group(members=(member0, member1), start=0.0, end=20.0)

    with caplog.at_level(logging.INFO):
        pieces = slicing_module._split_for_maximum(
            [group], DEFAULT_HARDWARE.min_chunk_seconds, DEFAULT_HARDWARE.max_chunk_seconds, GRID
        )

    assert len(pieces) == 2
    first, second = pieces
    # The default geometric split (10.0s, the group's midpoint) would have
    # landed 15% into member1; the snap instead lands exactly on its start.
    assert first.end == pytest.approx(member1_start, abs=1e-6)
    assert second.start == first.end
    assert "snapped to the start edge" in caplog.text
    assert "issue #70" in caplog.text
    # No mid-utterance warning: the snap actually escaped the segment.
    assert "cutting a sung phrase mid-utterance" not in caplog.text


def test_boundary_deep_into_a_segment_snaps_to_its_end(tmp_path, caplog):
    """The 92%-through fragment from the issue (chunk 38): a boundary
    landing 92% through a segment snaps forward to that segment's end
    instead, so the whole phrase stays in one chunk rather than handing the
    final 8% to the next one as an orphan fragment.

    ``member1``'s end is deliberately grid-exact (243 frames = 10.125s) for
    the same zero-residual reason as the shallow-cut test above.
    """
    member0 = make_aligned_segment(0, "everything before it", 0.0, 8.0, "Dianne")
    member1 = make_aligned_segment(
        1, "the parts they played in america's war.", 8.5625, 10.125, "Dianne"
    )
    group = slicing_module._Group(members=(member0, member1), start=0.0, end=20.0)

    with caplog.at_level(logging.INFO):
        pieces = slicing_module._split_for_maximum(
            [group], DEFAULT_HARDWARE.min_chunk_seconds, DEFAULT_HARDWARE.max_chunk_seconds, GRID
        )

    assert len(pieces) == 2
    first, second = pieces
    # The default geometric split (10.0s) would have landed 92% into
    # member1 (fragmenting the last 8%); the snap lands exactly on its end.
    assert first.end == pytest.approx(10.125, abs=1e-6)
    assert second.start == first.end
    assert "snapped to the end edge" in caplog.text
    assert "issue #70" in caplog.text
    assert "cutting a sung phrase mid-utterance" not in caplog.text


def test_snap_refused_when_it_would_violate_the_duration_window(tmp_path, caplog):
    """A snap that would satisfy the segment-edge preference but push the
    resulting chunk outside the duration window is refused -- the window is
    a harder constraint than the preference for a clean cut. The unsnapped,
    geometric boundary is used instead, and it still cuts mid-utterance here,
    so that gets logged at WARNING with the percentage through the segment.
    """
    member = make_aligned_segment(
        0, "the parts they played in america's war.", 2.0, 8.5, "Dianne"
    )
    group = slicing_module._Group(members=(member,), start=0.0, end=15.0)

    with caplog.at_level(logging.WARNING):
        pieces = slicing_module._split_for_maximum(
            [group], MAX8_HARDWARE.min_chunk_seconds, MAX8_HARDWARE.max_chunk_seconds, GRID
        )

    assert len(pieces) == 2
    first, second = pieces
    # The nearer edge (the segment's end, 8.5s) would quantize to ~8.708s,
    # outside the 5.167-8.0s window this profile enforces -- refused. The
    # unsnapped geometric split (7.5s raw) quantizes to exactly 8.0s instead,
    # which still lands inside the segment.
    assert first.end == pytest.approx(8.0, abs=1e-6)
    assert second.start == first.end
    assert "snapped to the" not in caplog.text
    assert "lands 92.3% through segment" in caplog.text
    assert "duration window" in caplog.text
    assert "issue #70" in caplog.text


def test_snap_refused_when_no_usable_segment_edge_exists(tmp_path, caplog):
    """A single continuous segment spanning the whole group has no interior
    edge to offer -- both candidate "edges" collapse onto the group's own
    start and end, which is not a real split point. The cut still lands
    inside the segment and is still logged, but no snap is even attempted.
    """
    segments = (
        make_aligned_segment(
            0,
            "we started this together side by side and we'll carry on despite the noise "
            "no matter how far we wander we will always find our way back home again",
            0.0,
            18.5,
            "Dianne",
        ),
    )
    group = slicing_module._Group(members=segments, start=0.0, end=18.5)

    with caplog.at_level(logging.WARNING):
        pieces = slicing_module._split_for_maximum(
            [group], DEFAULT_HARDWARE.min_chunk_seconds, DEFAULT_HARDWARE.max_chunk_seconds, GRID
        )

    assert len(pieces) == 2
    assert "snapped to the" not in caplog.text
    assert "lands 50.9% through segment" in caplog.text
    assert "issue #70" in caplog.text


def test_split_for_maximum_on_empty_groups_returns_no_pieces():
    """The zero-segment / wholly-instrumental case (issue #70's fourth named
    scenario): with no groups at all -- what `_merge_for_minimum` returns for
    a zero-segment alignment -- there is nothing to split and nothing to
    snap. `cover_instrumentals` is what tiles the resulting empty piece list
    across the whole track; see the "wholly unvoiced track" test in the
    instrumental-coverage section further down, which confirms that still
    works end-to-end after this change."""
    pieces = slicing_module._split_for_maximum(
        [], DEFAULT_HARDWARE.min_chunk_seconds, DEFAULT_HARDWARE.max_chunk_seconds, GRID
    )
    assert pieces == []


def test_snap_refused_when_edge_is_closer_to_cursor_than_the_trained_floor(tmp_path, caplog):
    """Regression test for a real bug found on "Deathless": the acceptance
    check compared the *clamped* duration against ``[eff_min, eff_max]``,
    which is vacuous whenever ``eff_min`` sits at (or near) H3's trained
    floor -- as it does on the real, production ``DEFAULT_HARDWARE``
    profile -- because ``clamp_to_trained`` forces the duration into that
    exact range regardless of how far it actually had to move the boundary.

    Measured live: on "Deathless" (57 aligned segments, real ``run.toml``),
    segment 7's start sat only 1.66s past the cursor. The old code logged
    "snapped to the start edge (106.630s)" and then, for the very same
    boundary, "lands 45.7% through segment index=7" -- because clamping
    had silently relocated the "snapped" boundary 3.5s past the edge it
    claimed to hit, right back inside the segment. All 6 of that run's
    snap attempts behaved identically: 6 INFOs, 7 WARNINGs (the 7th had no
    snap attempt at all), and not one boundary actually reached an edge.

    This reproduces that shape with round numbers: a merge-formed group
    whose only interior edge sits 1.66s past ``cursor`` -- structurally
    exactly what ``_merge_for_minimum`` always produces (the merge only
    happens because that edge is *closer* to the group's start than
    ``eff_min``, so it can never independently satisfy the padding-alone
    branch -- see this module's section docstring) -- with
    ``DEFAULT_HARDWARE``'s trained-floor-pinned ``eff_min``.
    """
    member = make_aligned_segment(
        1, "out of the heat and into the fire,", 1.66, 20.0, "Dianne"
    )
    group = slicing_module._Group(members=(member,), start=0.0, end=20.0)

    with caplog.at_level(logging.INFO):
        pieces = slicing_module._split_for_maximum(
            [group], DEFAULT_HARDWARE.min_chunk_seconds, DEFAULT_HARDWARE.max_chunk_seconds, GRID
        )

    assert len(pieces) == 2
    first = pieces[0]
    # The edge (1.66s) is far too close to cursor=0 for any grid point that
    # actually reaches it to clear the 5.167s trained floor, so the snap
    # must be refused outright -- the boundary used is the untouched,
    # unsnapped geometric default (raw target 10.0s, quantized up to
    # 10.125s), identical to what pre-#70 code would have produced.
    assert first.end == pytest.approx(243 / 24, abs=1e-6)
    # No accepted-snap claim, ever, for this boundary.
    assert "snapped to the" not in caplog.text
    # Exactly one honest report of the cut that could not be avoided.
    assert caplog.text.count("cutting a sung phrase mid-utterance") == 1
    assert "trained-range clamp" in caplog.text


def test_full_pipeline_never_falsely_claims_a_snap_that_did_not_happen(tmp_path, caplog):
    """End-to-end version of the regression above, through `slice_audio`
    rather than `_split_for_maximum` directly: a short segment forces a
    pass-1 merge, the merged group exceeds the max-duration bound, and pass
    2's only interior edge (the merged-in segment's own start, 2.3s past
    the group's start) is too close to the cursor for any snap to survive
    the trained-floor clamp -- so `slice_audio` must report the resulting
    mid-utterance cut honestly rather than claim a snap it didn't achieve.

    This is not a hypothetical: on the real "Deathless" alignment, every
    merge-formed group's interior edges are -- by construction of
    `_merge_for_minimum` (see this module's section docstring) -- within
    `eff_min` of that group's own start, which on the real, production
    hardware profile is pinned to H3's trained floor. So on real material,
    a pass-2 snap essentially never has room to succeed; what it *can* do
    is correctly warn about the cut, instead of silently rendering the
    wrong chunk with no error anywhere (the original defect) or, worse,
    lying about having fixed it.
    """
    segments = (
        make_aligned_segment(0, "oh yeah", 0.0, 2.0, "Dianne"),
        make_aligned_segment(
            1,
            "the parts they played in america's war and the memories that linger long after",
            2.3,
            17.0,
            "Dianne",
        ),
    )
    alignment = AlignmentResult(segments=segments, track_duration=20.0)
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)

    with caplog.at_level(logging.INFO):
        chunks = slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")

    _assert_timeline_sane(chunks)
    _assert_frame_grid_exact(chunks)

    # The honest outcome: no claimed snap, and exactly one warning about
    # the cut it genuinely could not avoid.
    assert "snapped to the" not in caplog.text
    assert caplog.text.count("cutting a sung phrase mid-utterance") == 1
    assert "issue #70" in caplog.text

    # No content lost regardless: every original segment's span is still
    # fully covered by some chunk's [start, end) window (same invariant
    # already checked elsewhere in this file for the padding/quantization
    # passes) -- the preference failing to activate must never regress the
    # pre-existing "never truncate vocal audio" guarantee.
    by_index = {seg.index: seg for seg in alignment.segments}
    covered_end = {}
    for chunk in chunks:
        for seg_index in chunk.source_segment_indices:
            covered_end[seg_index] = max(covered_end.get(seg_index, 0.0), chunk.end)
    for seg_index, seg in by_index.items():
        assert seg_index in covered_end
        assert covered_end[seg_index] >= seg.end - _EPS


# --------------------------------------------------------------------------- #
# issue #70, second mechanism: instrumental-coverage's own re-anchoring can
# ALSO land a chunk boundary inside a segment -- and measured on the real
# "Deathless" alignment, this is the *dominant* source (27 final mid-segment
# boundaries vs. pass 2's 7), not pass 2's max-duration split. This pass
# only reports it (at the boundary a render will actually use), the same
# "cut where it must and log" fallback pass 2 uses when no snap is safe --
# it does not attempt to avoid it; see `_log_final_boundary_segment_cuts`'s
# docstring for why extending the *avoidance* here is out of scope for a
# change with no render available to verify it against.
# --------------------------------------------------------------------------- #


def test_retiling_residue_landing_inside_a_segment_is_logged(caplog):
    """A gap narrower than H3's trained floor (124 frames, 5.167s) cannot
    host even one filler chunk (`_plan_frames_run` returns `()` for it), so
    `_cover_instrumentals` absorbs it entirely: the next piece is placed
    immediately after the previous one's end, with no filler at all, rather
    than at its own true (pre-retiling) start -- 1.0s earlier than passes
    1-3 placed it.

    Issue #79's `_prefer_vocal_onset` then recovers 1 grid step (0.708s) of
    that shift toward the segment's own first word (8.5s), since the
    preceding piece has room to grow and this piece has a step of headroom
    above its own floor -- landing the final start at 8.0s, not 7.292s. That
    refinement is a *compensated* transfer (see its docstring): it moves
    only this piece's start, never its end, so the piece's end is exactly
    what plain gap-absorption alone would have produced -- 1.0s earlier than
    passes 1-3 placed it, at 13.167s, which falls *inside* the segment's
    true 8.5-14.0s span (14.167s would have fully covered it). Pass 2 never
    had a boundary anywhere near this piece (it was never part of a
    max-duration split), so only this pass can see the cut.
    """
    seg0 = make_aligned_segment(0, "first line here", 0.0, 7.0, "Dianne")
    seg1 = make_aligned_segment(1, "second line here", 8.5, 14.0, "Dianne")
    piece0_end = 175 / 24  # grid-exact, 7.291666...s
    piece1_true_start = piece0_end + 1.0  # true gap: 1.0s, below the trained floor
    piece0 = slicing_module._Piece(
        members=(seg0,), start=0.0, end=piece0_end, is_split_continuation=False, frame_count=175
    )
    piece1 = slicing_module._Piece(
        members=(seg1,),
        start=piece1_true_start,
        end=piece1_true_start + 141 / 24,
        is_split_continuation=False,
        frame_count=141,
    )

    with caplog.at_level(logging.WARNING):
        covered = slicing_module._cover_instrumentals(
            [piece0, piece1],
            (seg0, seg1),
            track_duration=20.0,
            eff_min=DEFAULT_HARDWARE.min_chunk_seconds,
            eff_max=DEFAULT_HARDWARE.max_chunk_seconds,
            grid=GRID,
        )

    # The gap was fully absorbed, then issue #79's refinement recovered one
    # grid step of it: piece1 starts 1 step after piece0 ends, not exactly
    # where it ends. Its end is untouched -- the compensated transfer never
    # moves it -- so it is still 1.0s earlier than piece1's true start.
    retiled_piece1 = covered[1]
    assert retiled_piece1.start == pytest.approx(
        piece0_end + GRID.frames_to_seconds(GRID.step_frames), abs=1e-6
    )
    assert retiled_piece1.end == pytest.approx(piece0_end + 141 / 24, abs=1e-6)

    assert "Final chunk boundary" in caplog.text
    assert "after instrumental-coverage retiling" in caplog.text
    assert "lands 84.8% through segment index=1" in caplog.text
    assert "issue #70" in caplog.text
    # Distinguishable from pass 2's own wording -- this is a different
    # mechanism reporting a different (the actual, final) position.
    assert "No segment-edge snap" not in caplog.text


def test_no_final_boundary_warning_when_retiling_introduces_no_drift(caplog):
    """Control case: a gap that exactly matches a valid grid duration (here,
    the trained floor itself, 124 frames = 5.167s) tiles as a single filler
    chunk with zero residue, so the following piece lands exactly where
    passes 1-3 put it -- comfortably covering its own segment, same shape
    as the drifting case above -- and nothing is logged."""
    seg0 = make_aligned_segment(0, "first line here", 0.0, 7.0, "Dianne")
    seg1 = make_aligned_segment(1, "second line here", 12.6, 18.2, "Dianne")
    piece0_end = 175 / 24  # 7.291666...s
    gap = 124 / 24  # 5.166666...s -- exactly the trained floor, zero-residue
    piece1_start = piece0_end + gap  # 12.458333...s
    piece0 = slicing_module._Piece(
        members=(seg0,), start=0.0, end=piece0_end, is_split_continuation=False, frame_count=175
    )
    piece1 = slicing_module._Piece(
        members=(seg1,),
        start=piece1_start,
        end=piece1_start + 141 / 24,
        is_split_continuation=False,
        frame_count=141,
    )

    with caplog.at_level(logging.WARNING):
        covered = slicing_module._cover_instrumentals(
            [piece0, piece1],
            (seg0, seg1),
            track_duration=20.0,
            eff_min=DEFAULT_HARDWARE.min_chunk_seconds,
            eff_max=DEFAULT_HARDWARE.max_chunk_seconds,
            grid=GRID,
        )

    # covered[0] is piece0 (no leading gap, since piece0.start == 0.0);
    # covered[1] is the single zero-residue filler chunk covering the gap;
    # covered[2] is piece1, followed by trailing filler out to track_duration.
    retiled_piece1 = covered[2]
    assert retiled_piece1.start == pytest.approx(piece1_start, abs=1e-6)
    assert "Final chunk boundary" not in caplog.text


# --------------------------------------------------------------------------- #
# Large instrumental gaps: padding must not manufacture bogus long chunks
# --------------------------------------------------------------------------- #


def test_segments_with_large_gaps_stay_chronological_and_bounded(tmp_path):
    alignment = make_alignment_result_with_gaps()
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)
    chunks = slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")

    _assert_timeline_sane(chunks)
    _assert_frame_grid_exact(chunks)

    # Character identity must survive slicing untouched.
    characters = [c.character for c in chunks]
    assert "Dianne" in characters
    assert "Marcus" in characters


# --------------------------------------------------------------------------- #
# Empty input and chunk id bookkeeping
# --------------------------------------------------------------------------- #


def test_empty_alignment_returns_no_chunks(tmp_path):
    alignment = AlignmentResult(segments=(), track_duration=10.0)
    master = write_silent_wav(tmp_path / "master.wav", 10.0)
    chunks = slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")
    assert chunks == ()


def test_chunk_ids_are_sequential_from_zero(tmp_path):
    alignment = make_alignment_result_normal_song()
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)
    chunks = slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")
    assert [c.chunk_id for c in chunks] == list(range(len(chunks)))


def test_chunks_dir_created_if_missing(tmp_path):
    alignment = make_alignment_result_normal_song()
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)
    chunks_dir = tmp_path / "does" / "not" / "exist" / "yet"
    assert not chunks_dir.exists()
    slice_audio(master, alignment, DEFAULT_HARDWARE, chunks_dir)
    assert chunks_dir.exists()


def test_logs_info_on_successful_slice(tmp_path, caplog):
    alignment = make_alignment_result_normal_song()
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)
    with caplog.at_level(logging.INFO):
        slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")
    assert "chunk" in caplog.text.lower()


# --------------------------------------------------------------------------- #
# issue #20: frame-grid quantization -- snapping up, snapping down, and
# absorbing the remainder into padding rather than vocal content.
# --------------------------------------------------------------------------- #


def test_frame_count_is_set_and_valid_for_every_chunk(tmp_path):
    for factory in (
        make_alignment_result_normal_song,
        make_alignment_result_short_segments,
        make_alignment_result_long_segment,
        make_alignment_result_with_gaps,
    ):
        alignment = factory()
        master = write_silent_wav(tmp_path / f"{factory.__name__}.wav", alignment.track_duration)
        chunks = slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / factory.__name__)
        assert chunks, f"{factory.__name__} produced no chunks"
        _assert_frame_grid_exact(chunks)


def test_duration_snaps_up_to_nearest_grid_point(tmp_path):
    # A single, unpadded 5.6s segment: 5.6s = 134.4 frames. The nearest grid
    # point above (141 frames = 5.875s) is closer than the one below (124
    # frames = 5.1667s), so this should round UP.
    segments = (make_aligned_segment(0, "a short steady line of singing", 0.0, 5.6, "Dianne"),)
    alignment = AlignmentResult(segments=segments, track_duration=20.0)
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)
    chunks = slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.frame_count == 141
    assert chunk.duration == pytest.approx(141 / 24, abs=1e-6)
    assert chunk.duration > 5.6  # rounded up, not down
    # Vocal content is still fully covered.
    assert chunk.start <= segments[0].start + _EPS
    assert chunk.end >= segments[0].end - _EPS


def test_duration_snaps_down_absorbing_padding_not_vocal_content(tmp_path):
    # A short 2.0s vocal segment padded (by a hand-built profile whose
    # min_chunk_seconds is a non-grid 6.0s) up to exactly 6.0s = 144 frames.
    # The nearest grid point below (141 frames = 5.875s) is closer than the
    # one above (158 frames = 6.5833s), so this should round DOWN --
    # shrinking the *padding* (6.0s -> 5.875s) while the 2.0s of real vocal
    # content stays fully intact within it.
    padded_profile = HardwareProfile(
        name="test-padded-min", vram_gb=24.0, min_chunk_seconds=6.0, max_chunk_seconds=15.0
    )
    segments = (make_aligned_segment(0, "oh yeah", 0.0, 2.0, "Dianne"),)
    alignment = AlignmentResult(segments=segments, track_duration=30.0)
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)
    chunks = slice_audio(master, alignment, padded_profile, tmp_path / "chunks")

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.frame_count == 141
    assert chunk.duration == pytest.approx(141 / 24, abs=1e-6)
    assert chunk.duration < 6.0  # snapped down from the raw 6.0s padded duration
    # The original vocal span must still be fully covered -- the shrink
    # only ever comes out of padding, never the lyric content itself.
    assert chunk.start <= segments[0].start + _EPS
    assert chunk.end >= segments[0].end - _EPS


def test_remainder_absorbed_into_padding_never_drops_vocal_content(tmp_path):
    # Same scenario as the snap-down case, generalized: across every chunk
    # in a mixed run, the emitted [start, end] must always be a superset of
    # every member segment's own [start, end] -- quantization may only ever
    # add time, never remove real lyric audio.
    alignment = make_alignment_result_short_segments()
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)
    chunks = slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")

    by_index = {seg.index: seg for seg in alignment.segments}
    for chunk in chunks:
        for seg_index in chunk.source_segment_indices:
            seg = by_index[seg_index]
            assert chunk.start <= seg.start + _EPS
            assert chunk.end >= seg.end - _EPS


# --------------------------------------------------------------------------- #
# issue #20: clamping requested min/max into H3's trained frame range
# --------------------------------------------------------------------------- #


def test_min_below_trained_floor_is_clamped_with_warning(tmp_path, caplog):
    profile = HardwareProfile(
        name="stale-profile", vram_gb=24.0, min_chunk_seconds=1.0, max_chunk_seconds=15.0
    )
    segments = (make_aligned_segment(0, "a short line", 0.0, 2.0, "Dianne"),)
    alignment = AlignmentResult(segments=segments, track_duration=20.0)
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)

    with caplog.at_level(logging.WARNING):
        chunks = slice_audio(master, alignment, profile, tmp_path / "chunks")

    assert "1.000" in caplog.text
    assert "5.167" in caplog.text
    assert "stale-profile" in caplog.text
    # The clamp actually took effect: the chunk still meets the trained
    # floor, not the stale 1.0s request.
    assert chunks[0].duration >= 5.0


def test_max_above_trained_ceiling_is_clamped_with_warning(tmp_path, caplog):
    # Mirrors the pre-#20 PROFILE_48GB bug: a profile asking for more than
    # the model was trained on.
    profile = HardwareProfile(
        name="too-generous", vram_gb=48.0, min_chunk_seconds=5.2, max_chunk_seconds=24.0
    )
    alignment = make_alignment_result_long_segment()  # 18.5s single segment
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)

    with caplog.at_level(logging.WARNING):
        chunks = slice_audio(master, alignment, profile, tmp_path / "chunks")

    assert "24.000" in caplog.text
    assert "15.083" in caplog.text
    assert "too-generous" in caplog.text
    # The clamp took effect: the 18.5s segment still got split (it would not
    # have, against the stale 24.0s ceiling).
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.frame_count <= 362


def test_unsatisfiable_window_after_clamping_raises(tmp_path, caplog):
    # min_chunk_seconds (20.0) survives clamping unchanged (it's already
    # above the trained floor), but max_chunk_seconds (25.0) gets clamped
    # down to ~15.08s -- leaving effective min > effective max, which is not
    # a window slice_audio can honor.
    profile = HardwareProfile(
        name="impossible", vram_gb=24.0, min_chunk_seconds=20.0, max_chunk_seconds=25.0
    )
    segments = (make_aligned_segment(0, "line", 0.0, 6.0, "Dianne"),)
    alignment = AlignmentResult(segments=segments, track_duration=30.0)
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)

    with caplog.at_level(logging.ERROR), pytest.raises(ValueError, match="impossible"):
        slice_audio(master, alignment, profile, tmp_path / "chunks")
    assert "20.000" in caplog.text
    assert "15.083" in caplog.text


def test_quantization_re_snaps_when_both_padding_gaps_are_tight(tmp_path, caplog):
    # A single 5.2s segment sitting almost flush against both the track's
    # start (0.05s of backward room) and the track's end (0.05s of forward
    # room) -- 0.1s combined, well short of the ~0.675s of padding needed to
    # reach the nearest safe grid point (5.875s/141 frames). This exercises
    # the "insufficient room" re-snap fallback in ``_quantize_single_piece``:
    # duration and frame_count must still match exactly even though the
    # original grid target could not be fully realized.
    segments = (make_aligned_segment(0, "one line", 0.05, 5.25, "Dianne"),)
    alignment = AlignmentResult(segments=segments, track_duration=5.30)
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)

    with caplog.at_level(logging.WARNING):
        chunks = slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")

    assert "only" in caplog.text and "instrumental padding is available" in caplog.text
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.duration == pytest.approx(GRID.frames_to_seconds(chunk.frame_count), abs=1e-6)
    assert chunk.start <= segments[0].start + _EPS
    assert chunk.end >= segments[0].end - _EPS


def test_quantization_overlap_from_insufficient_padding_room_still_raises(tmp_path):
    # Same tight-padding scenario as above, but with a *second* segment
    # crowding in right after the first -- so the grid-quantization growth
    # this chunk needs would run straight into the next chunk's true start.
    # This must not be silently absorbed: the pre-existing timeline-drift
    # guard is the explicit backstop for a configuration this tight.
    segments = (
        make_aligned_segment(0, "one", 0.05, 5.25, "Dianne"),
        make_aligned_segment(1, "two", 5.30, 10.5, "Dianne"),
    )
    alignment = AlignmentResult(segments=segments, track_duration=15.0)
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)

    with pytest.raises(ValueError, match="precedes previous chunk end"):
        slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")


# --------------------------------------------------------------------------- #
# issue #20: the ~30-chunk no-cumulative-drift acceptance test
# --------------------------------------------------------------------------- #


def _make_long_song_alignment(n_chunks: int = 30) -> AlignmentResult:
    """A synthetic ~n_chunks-segment song with durations that deliberately
    straddle grid points in both directions (some snap up, some snap down
    once padded) and small, varying instrumental gaps between lines --
    representative of a real forced-alignment timeline, unlike the
    hand-picked single-segment unit tests above."""
    segments = []
    cursor = 0.0
    for i in range(n_chunks):
        # Cycle durations from 5.3s to 9.8s in 0.5s steps -- deliberately
        # off-grid so quantization is exercised on every single chunk.
        duration = 5.3 + (i % 10) * 0.5
        start = cursor
        end = start + duration
        segments.append(
            make_aligned_segment(i, f"line number {i} of the song", start, end, "Dianne")
        )
        # Grid step is 17/24 ~= 0.708s and quantization always rounds UP for
        # an un-padded single segment (see slicing._quantize_single_piece --
        # "nearest" that would round below the true vocal span is always
        # overridden to round up instead, to avoid truncating lyric audio),
        # so the gap must comfortably exceed one grid step or the padding
        # this chunk needs cannot fit before the next segment's true start.
        gap = 1.0 + (i % 3) * 0.4  # 1.0s - 1.8s instrumental gap
        cursor = end + gap
    track_duration = cursor + 2.0
    return AlignmentResult(segments=tuple(segments), track_duration=track_duration)


def test_thirty_chunk_run_has_zero_accumulated_drift(tmp_path):
    """The defect issue #20 exists to fix: without per-chunk quantization,
    each chunk's rendered video duration would silently round to H3's frame
    grid at execution time while the audio stem stayed at the unquantized
    duration, and that per-chunk mismatch would accumulate across the song.
    With quantization done here, each chunk's audio is sliced to *exactly*
    its frame_count's implied duration, so there is nothing left to
    accumulate: the error is zero after 1 chunk, and it is still exactly
    zero after 30.
    """
    alignment = _make_long_song_alignment(30)
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)
    chunks = slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")

    assert len(chunks) == 30
    _assert_timeline_sane(chunks)
    _assert_frame_grid_exact(chunks)

    # The core drift assertion: per-chunk audio duration vs. what Stage 4a
    # will request as `length` (frame_count) match to within floating-point
    # precision for *every* chunk -- not just on average. Summed over 30
    # chunks the total mismatch is therefore exactly zero, not merely small.
    total_mismatch = sum(
        abs(chunk.duration - GRID.frames_to_seconds(chunk.frame_count)) for chunk in chunks
    )
    assert total_mismatch < 30 * 1e-6

    # Every original segment's vocal content is still fully covered and the
    # chunk sequence never drifts backwards relative to the original
    # alignment timeline -- each segment's true start is read directly off
    # the immutable input, never recomputed from a previous chunk's
    # (possibly rounded) end, so nothing here can compound.
    by_index = {seg.index: seg for seg in alignment.segments}
    for chunk in chunks:
        for seg_index in chunk.source_segment_indices:
            seg = by_index[seg_index]
            assert chunk.start <= seg.start + _EPS
            assert chunk.end >= seg.end - _EPS

    # And the exported wav files really do match the declared durations.
    for chunk in chunks:
        exported_seconds = _wav_duration_seconds(chunk.audio_file)
        assert exported_seconds == pytest.approx(chunk.duration, abs=0.02)


def test_thirty_chunk_run_matches_unquantized_baseline_within_one_grid_step_per_chunk(tmp_path):
    """Sanity check on the *magnitude* of what quantization changes: total
    rendered duration across the run should track the raw, unquantized
    total closely (bounded by a small constant per chunk), confirming
    quantization is a per-chunk rounding correction, not a systematic
    lengthening or shortening of the whole song."""
    alignment = _make_long_song_alignment(30)
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)
    chunks = slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")

    raw_total = sum(seg.duration for seg in alignment.segments)
    quantized_total = sum(chunk.duration for chunk in chunks)
    one_grid_step = GRID.step_frames / GRID.fps
    assert abs(quantized_total - raw_total) < len(chunks) * one_grid_step


# --------------------------------------------------------------------------- #
# issue #20's index-space guard: ChunkFrameMismatchError
# --------------------------------------------------------------------------- #
#
# A chunk's frame_count and its sliced duration are computed together in
# three different code paths (pass 2's split-quantize loop, pass 3's
# quantize-and-pad, and the untouched pass-through) before landing on the
# same AudioChunk -- exactly the kind of index-space seam this project has
# been bitten by before (AlignedSegment.index vs chunk_id confusion). These
# tests monkeypatch the pass-3 quantizer to simulate that seam breaking, and
# confirm slice_audio refuses to silently emit a mismatched chunk.


def test_chunk_frame_mismatch_error_raised_for_invalid_frame_count(tmp_path, monkeypatch):
    import music_video_maker.slicing as slicing_module

    def _broken_quantize(piece, grid, prev_end, next_boundary):
        # Simulate a bug that never assigns a frame_count.
        return slicing_module._Piece(
            members=piece.members,
            start=piece.start,
            end=piece.end,
            is_split_continuation=piece.is_split_continuation,
            frame_count=None,
        )

    monkeypatch.setattr(slicing_module, "_quantize_single_piece", _broken_quantize)

    segments = (make_aligned_segment(0, "line", 0.0, 6.0, "Dianne"),)
    alignment = AlignmentResult(segments=segments, track_duration=20.0)
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)

    with pytest.raises(slicing_module.ChunkFrameMismatchError, match="not a valid H3 grid point"):
        slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")


def test_chunk_frame_mismatch_error_raised_when_duration_disagrees_with_frame_count(
    tmp_path, monkeypatch
):
    import music_video_maker.slicing as slicing_module

    def _broken_quantize(piece, grid, prev_end, next_boundary):
        # Valid frame_count, but deliberately mismatched against the actual
        # [start, end) span -- the exact bug class this guard exists for.
        return slicing_module._Piece(
            members=piece.members,
            start=piece.start,
            end=piece.end,
            is_split_continuation=piece.is_split_continuation,
            frame_count=362,  # 15.083s -- does not match this short piece
        )

    monkeypatch.setattr(slicing_module, "_quantize_single_piece", _broken_quantize)

    segments = (make_aligned_segment(0, "line", 0.0, 6.0, "Dianne"),)
    alignment = AlignmentResult(segments=segments, track_duration=20.0)
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)

    with pytest.raises(slicing_module.ChunkFrameMismatchError, match="implies duration"):
        slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")


# --------------------------------------------------------------------------- #
# Misc pre-existing behaviors retained from #4
# --------------------------------------------------------------------------- #


def test_track_running_out_of_room_emits_short_final_chunk_with_warning(tmp_path, caplog):
    # The very last segment is too short to reach the minimum even after
    # padding all the way to the track's end -- #4's original "accept the
    # shortfall" behavior, unchanged by #20 beyond the raised threshold.
    segments = (make_aligned_segment(0, "last word", 9.0, 9.5, "Dianne"),)
    alignment = AlignmentResult(segments=segments, track_duration=9.6)
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)

    with caplog.at_level(logging.WARNING):
        chunks = slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")

    assert "cannot reach the" in caplog.text and "minimum" in caplog.text
    assert len(chunks) == 1
    assert chunks[0].end <= alignment.track_duration + _EPS

    # Issue #20 defect (a), on the one path that can still reach it. Pass 1
    # gives up on the minimum here (the track itself runs out of room), so
    # this chunk arrives at quantization *below* the trained floor -- the
    # only case where clamp_to_trained actually changes the answer. Without
    # it the chunk would render at 22 frames (0.92s), far outside H3's
    # trained 124-362 range, which is exactly the out-of-distribution
    # rendering #20 exists to prevent. The floor wins over the short raw
    # duration: the chunk is padded backwards into the preceding
    # instrumental time rather than rendered out of range.
    assert chunks[0].frame_count == GRID.trained_min_frames
    assert chunks[0].duration == pytest.approx(
        GRID.frames_to_seconds(GRID.trained_min_frames), abs=1e-6
    )


def test_merged_chunk_with_differing_characters_attributes_to_dominant_voice(tmp_path, caplog):
    """Issue #40: a merge attributes to whichever segment contributed the most
    voiced duration, not whichever came first. Dianne's segment (2.9s) outlasts
    Marcus's (2.0s), so the chunk must resolve to Dianne even though Marcus is
    first in timeline order -- the exact "first-wins misattributes a handover"
    bug reported in #40.
    """
    segments = (
        make_aligned_segment(0, "his line", 0.0, 2.0, "Marcus"),
        make_aligned_segment(1, "her line", 2.1, 5.0, "Dianne"),
    )
    alignment = AlignmentResult(segments=segments, track_duration=10.0)
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)

    with caplog.at_level(logging.WARNING):
        chunks = slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")

    assert len(chunks) == 1
    assert chunks[0].character == "Dianne"
    # The warning still fires (issue #40 keeps it), and now names the winner
    # and the voiced-duration numbers that decided it -- not just the bare
    # fact that characters differed.
    assert "differing characters" in caplog.text
    assert "Dianne" in caplog.text
    assert "2.900" in caplog.text  # Dianne's own contributed voiced duration
    assert "4.900" in caplog.text  # total voiced duration across both members


def test_merged_chunk_one_word_segment_loses_to_six_word_segment(tmp_path, caplog):
    """Acceptance criterion from issue #40: a 1-word segment from A merged with
    a 6-word segment from B attributes to B. This is the real-world case from
    "The Lucky Ones" chunk 26 -- Jan's trailing "defenestrated." handed off to
    Dianne's "There was a time I felt alone", and the chunk should read as
    Dianne's, not Jan's.
    """
    segments = (
        make_aligned_segment(0, "defenestrated", 0.0, 0.3, "Jan"),
        make_aligned_segment(1, "there was a time i felt", 0.4, 5.0, "Dianne"),
    )
    alignment = AlignmentResult(segments=segments, track_duration=10.0)
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)

    with caplog.at_level(logging.WARNING):
        chunks = slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")

    assert len(chunks) == 1
    assert chunks[0].character == "Dianne"
    assert chunks[0].characters == ("Dianne",)


def test_merged_chunk_attribution_uses_voiced_duration_not_word_count(tmp_path):
    """Issue #40 picks voiced duration, not word count, as the measure of
    "who dominates this chunk" -- a single held note can outlast several short
    words. Marcus has more words but far less voiced time than Dianne's long
    held note, so Dianne must still win.
    """
    segments = (
        make_aligned_segment(0, "one two three", 0.0, 1.0, "Marcus"),
        make_aligned_segment(1, "ohhhh", 1.1, 6.0, "Dianne"),
    )
    alignment = AlignmentResult(segments=segments, track_duration=10.0)
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)

    chunks = slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")

    assert len(chunks) == 1
    assert chunks[0].character == "Dianne"


def test_merged_chunk_tie_in_voiced_duration_keeps_first_segment(tmp_path):
    """Ties keep today's first-wins behaviour (issue #40's explicit carve-out)."""
    segments = (
        make_aligned_segment(0, "his line here", 0.0, 2.5, "Marcus"),
        make_aligned_segment(1, "her line here", 2.6, 5.1, "Dianne"),
    )
    alignment = AlignmentResult(segments=segments, track_duration=10.0)
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)

    chunks = slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")

    assert len(chunks) == 1
    assert chunks[0].character == "Marcus"


def test_merged_chunk_with_same_character_behaves_as_before(tmp_path, caplog):
    """Acceptance criterion from issue #40: a merge of two segments from the
    same singer is unaffected by the dominant-voice attribution logic -- no
    warning, and the (only) character resolves normally.
    """
    segments = (
        make_aligned_segment(0, "a", 0.0, 0.3, "Dianne"),
        make_aligned_segment(1, "b c d e f g", 0.4, 5.0, "Dianne"),
    )
    alignment = AlignmentResult(segments=segments, track_duration=10.0)
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)

    with caplog.at_level(logging.WARNING):
        chunks = slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")

    assert len(chunks) == 1
    assert chunks[0].character == "Dianne"
    assert "differing characters" not in caplog.text


# --------------------------------------------------------------------------- #
# Issue #92: a merged chunk is prompted with ONLY the dominant character's
# words, never the full span's text -- the attribution rule and the text
# rule used to disagree, and that disagreement is the defect (7:57 "singing
# the right words, but a couple seconds behind the music" on "Deathless").
# --------------------------------------------------------------------------- #


def test_merged_chunk_is_prompted_with_only_the_dominant_characters_words(tmp_path):
    """The core #92 fix: Dianne wins the merge (her segment is longer), and
    the chunk's ``text`` must be exactly her words -- not Marcus's "his
    line" prepended to it, which is what the pre-#92 code produced."""
    segments = (
        make_aligned_segment(0, "his line", 0.0, 2.0, "Marcus"),
        make_aligned_segment(1, "her line", 2.1, 5.0, "Dianne"),
    )
    alignment = AlignmentResult(segments=segments, track_duration=10.0)
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)

    chunks = slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")

    assert len(chunks) == 1
    assert chunks[0].character == "Dianne"
    assert chunks[0].characters == ("Dianne",)
    assert chunks[0].text == "her line"


def test_single_character_chunk_text_is_untouched_by_the_92_narrowing(tmp_path):
    """The regression guard that matters most: a chunk with only one
    character in it must be byte-identical to before -- narrowing to "the
    dominant character's members" is a no-op when there is only one."""
    segments = (make_aligned_segment(0, "one two three four five", 0.0, 6.0, "Dianne"),)
    alignment = AlignmentResult(segments=segments, track_duration=10.0)
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)

    chunks = slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")

    assert len(chunks) == 1
    assert chunks[0].text == "one two three four five"


def test_dominant_character_member_uses_in_chunk_overlap_not_whole_segment_duration():
    """Issue #92's replacement rule, isolated: Marcus's segment is long
    (8.0s) but only barely clips the chunk's tail (0.5s inside [0.0, 5.0)));
    Dianne's segment is short (3.0s) but wholly inside the chunk. The OLD
    whole-segment-duration rule would pick Marcus (8.0s > 3.0s); the in-chunk
    -overlap rule must pick Dianne (3.0s > 0.5s) -- the two rules disagree,
    and the chunk is what gets rendered."""
    marcus = make_aligned_segment(0, "his long song continues on and on", 4.5, 12.5, "Marcus")
    dianne = make_aligned_segment(1, "her short line", 0.0, 3.0, "Dianne")

    dominant = slicing_module._dominant_character_member((marcus, dianne), 0.0, 5.0)

    assert dominant.character == "Dianne"


def test_dominant_character_member_tie_keeps_earliest_character():
    """Ties keep today's first-wins behaviour (issue #40's explicit
    carve-out, preserved by #92's replacement measure)."""
    marcus = make_aligned_segment(0, "his line here", 0.0, 2.5, "Marcus")
    dianne = make_aligned_segment(1, "her line here", 2.5, 5.0, "Dianne")

    dominant = slicing_module._dominant_character_member((marcus, dianne), 0.0, 5.0)

    assert dominant.character == "Marcus"


def test_prompted_members_falls_back_to_full_text_when_narrowing_empties_it(caplog):
    """Guard case: Dianne is the dominant character by in-chunk voiced
    overlap (2.0s vs Marcus's 1.0s), but her only word's midpoint (1.0s)
    falls BEFORE the window starts (2.0s), so narrowing to just her member
    would leave nothing prompted at all. Falls back to the full tuple and
    logs a warning rather than silently emptying the prompt."""
    dianne = _word_seg(0, "her", 0.0, 4.0, 0.0, 2.0, character="Dianne")
    marcus = _word_seg(1, "his", 4.0, 5.0, 4.0, 5.0, character="Marcus")

    with caplog.at_level(logging.WARNING):
        narrowed = slicing_module._prompted_members((dianne, marcus), 2.0, 5.0)

    assert narrowed == (dianne, marcus)
    assert "falling back to the full" in caplog.text
    assert "'Dianne'" in caplog.text


def test_merged_chunk_warning_names_the_dropped_words(tmp_path, caplog):
    """The rewritten WARNING (issue #92) must name the words that ARE
    audible in the stem but deliberately absent from the prompt -- not just
    the bare fact that characters differed."""
    segments = (
        make_aligned_segment(0, "his line", 0.0, 2.0, "Marcus"),
        make_aligned_segment(1, "her line", 2.1, 5.0, "Dianne"),
    )
    alignment = AlignmentResult(segments=segments, track_duration=10.0)
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)

    with caplog.at_level(logging.WARNING):
        chunks = slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")

    assert chunks[0].character == "Dianne"
    assert "'his line'" in caplog.text  # dropped from the prompt, but named
    assert "'her line'" in caplog.text  # what IS prompted
    assert "issue #92" in caplog.text


def test_log_leading_vocal_offset_reports_the_dominant_characters_onset(caplog):
    """Issue #92: on a merged chunk, the leading-vocal-offset report must
    name the ATTRIBUTED singer's own onset -- not whichever member's word
    happens to start earliest. Marcus's word starts at the chunk's own
    start (0.0s offset if it were reported), but he contributes only 1.0s of
    in-chunk voice; Dianne is dominant (4.0s) and her word starts 3.0s into
    the chunk. Pre-#92, the pooled onset across both members would have
    reported 0.000s (Marcus's) and stayed silent."""
    marcus = _word_seg(0, "word", 0.0, 1.0, 0.0, 1.0, character="Marcus")
    dianne = _word_seg(1, "word", 1.0, 5.0, 3.0, 3.5, character="Dianne")
    piece = slicing_module._Piece(
        members=(marcus, dianne), start=0.0, end=5.0, is_split_continuation=False,
        frame_count=120,
    )

    with caplog.at_level(logging.INFO):
        slicing_module._log_leading_vocal_offset([piece], (marcus, dianne))

    assert "starting 3.000s into its own span" in caplog.text
    assert "starting 0.000s into its own span" not in caplog.text


# --------------------------------------------------------------------------- #
# Instrumental coverage (contiguous timeline tiling)
#
# Without this, slice_audio emits chunks only for *voiced* spans. On a real
# song that is well under half the runtime -- "The Lucky Ones" aligns to
# 134.9s of vocals across a 261.7s track. Stage 5 concatenates chunks
# back-to-back with `-c:v copy`, so every skipped instrumental span is
# squeezed out of the video while the muxed master audio keeps it: the video
# runs short and every chunk after the first gap plays against the wrong
# moment of the song.
#
# The fix is contiguous tiling. `cover_instrumentals=True` fills the unvoiced
# spans with filler chunks and re-anchors every chunk so that chunk N starts
# exactly where chunk N-1 ended. That makes a chunk's position in the
# concatenated video identical to its slice position in the master by
# construction, which is the only way the final mux can be in sync.
# --------------------------------------------------------------------------- #


def _assert_contiguous_from_zero(chunks: tuple[AudioChunk, ...]) -> None:
    """The sync invariant: video position == audio position, for every chunk.

    Stage 5 concatenates, so chunk N's offset in the final video is the sum of
    durations 0..N-1. Asserting that equals chunk N's own ``start`` (its slice
    offset into the master) is exactly asserting the final mux is in sync.
    """
    assert chunks[0].start == pytest.approx(0.0, abs=_EPS)
    running = 0.0
    for chunk in chunks:
        assert chunk.start == pytest.approx(running, abs=1e-6)
        running += chunk.duration
        assert chunk.end == pytest.approx(running, abs=1e-6)


def test_instrumental_coverage_tiles_the_whole_timeline_contiguously(tmp_path):
    alignment = make_alignment_result_with_gaps()
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)

    chunks = slice_audio(
        master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks", cover_instrumentals=True
    )

    _assert_timeline_sane(chunks)
    _assert_frame_grid_exact(chunks)
    _assert_contiguous_from_zero(chunks)

    # Coverage reaches the end of the track to within one chunk's worth of
    # grid rounding -- never 30s short the way gap-skipping was.
    covered = sum(c.duration for c in chunks)
    assert covered == pytest.approx(
        alignment.track_duration, abs=GRID.frames_to_seconds(GRID.step_frames)
    )


def test_instrumental_coverage_fills_a_long_gap_with_filler_chunks(tmp_path):
    alignment = make_alignment_result_with_gaps()  # 30s instrumental at 5.0-35.0
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)

    chunks = slice_audio(
        master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks", cover_instrumentals=True
    )

    filler = [c for c in chunks if c.is_instrumental]
    assert filler, "the 30s instrumental gap must be covered by filler chunks"

    # Filler carries no lyric and no source segments -- Stage 2b keys its
    # instrumental clause off the empty text.
    for chunk in filler:
        assert chunk.text == ""
        assert chunk.source_segment_indices == ()

    # The 30s instrumental is spanned by filler rather than left as a hole.
    # It is wider than one max-length chunk, so it takes more than one.
    gap_filler = [c for c in filler if 5.0 <= c.start < 34.0]
    assert len(gap_filler) >= 2
    assert sum(c.duration for c in gap_filler) >= 25.0


def test_instrumental_coverage_covers_intro_and_outro(tmp_path):
    segments = (
        make_aligned_segment(0, "a line arrives late", 20.0, 26.0, "Dianne"),
    )
    alignment = AlignmentResult(segments=segments, track_duration=60.0)
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)

    chunks = slice_audio(
        master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks", cover_instrumentals=True
    )

    _assert_contiguous_from_zero(chunks)
    # The 20s intro before the first lyric is covered rather than skipped.
    assert chunks[0].is_instrumental
    assert chunks[0].start == pytest.approx(0.0, abs=_EPS)
    # ...and the 34s outro after the last one.
    assert chunks[-1].is_instrumental
    assert chunks[-1].end > 55.0


def test_instrumental_coverage_never_emits_below_the_trained_minimum(tmp_path):
    """A gap far too short to be its own chunk must not become a runt chunk.

    H3 is only trained down to 124 frames; emitting a 0.4s filler to patch a
    0.4s hole would render out of distribution. Small holes get absorbed by
    the neighbouring chunk instead.
    """
    segments = (
        make_aligned_segment(0, "first line here", 0.0, 6.0, "Dianne"),
        # 0.4s hole -- far below the 5.167s trained floor.
        make_aligned_segment(1, "second line here", 6.4, 12.0, "Dianne"),
    )
    alignment = AlignmentResult(segments=segments, track_duration=20.0)
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)

    chunks = slice_audio(
        master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks", cover_instrumentals=True
    )

    _assert_frame_grid_exact(chunks)  # enforces >= trained_min_frames
    _assert_contiguous_from_zero(chunks)


def test_instrumental_coverage_preserves_lyric_chunk_text_and_character(tmp_path):
    alignment = make_alignment_result_with_gaps()
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)

    chunks = slice_audio(
        master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks", cover_instrumentals=True
    )

    voiced = [c for c in chunks if not c.is_instrumental]
    assert voiced, "lyric chunks must survive gap filling"
    joined = " ".join(c.text for c in voiced)
    assert "count the days until the sun comes back" in joined
    assert "nothing but the echo of a drum" in joined
    assert {c.character for c in voiced} == {"Dianne", "Marcus"}


def test_instrumental_coverage_writes_a_wav_for_every_chunk(tmp_path):
    alignment = make_alignment_result_with_gaps()
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)
    chunks_dir = tmp_path / "chunks"

    chunks = slice_audio(
        master, alignment, DEFAULT_HARDWARE, chunks_dir, cover_instrumentals=True
    )

    for chunk in chunks:
        assert chunk.audio_file.exists()
        assert _wav_duration_seconds(chunk.audio_file) == pytest.approx(chunk.duration, abs=0.01)


def test_instrumental_coverage_tiles_a_wholly_unvoiced_track(tmp_path):
    """A song with ZERO aligned segments (an empty lyrics_file, e.g. because
    no one is ever shown singing even though the audio has vocals) must still
    get a full, contiguous chunk timeline when cover_instrumentals is on --
    the whole point of "the chunk timeline must cover the whole track".

    Before this test, ``slice_audio`` bailed out with an early
    ``if not alignment.segments: return ()`` guard that fired regardless of
    ``cover_instrumentals``, so this case produced zero chunks and the run
    failed outright rather than rendering an all-instrumental video."""
    alignment = AlignmentResult(segments=(), track_duration=30.0)
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)

    chunks = slice_audio(
        master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks", cover_instrumentals=True
    )

    assert chunks, "zero segments + cover_instrumentals=True must still tile the track"
    _assert_timeline_sane(chunks)
    _assert_frame_grid_exact(chunks)
    _assert_contiguous_from_zero(chunks)
    assert all(c.is_instrumental for c in chunks)
    assert all(c.text == "" for c in chunks)
    covered = sum(c.duration for c in chunks)
    assert covered == pytest.approx(
        alignment.track_duration, abs=GRID.frames_to_seconds(GRID.step_frames)
    )


def test_instrumental_coverage_is_off_by_default(tmp_path):
    """The flag is opt-in: the default path stays gap-skipping, so nothing
    that already depends on segment-anchored chunk boundaries changes."""
    alignment = make_alignment_result_with_gaps()
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)

    default_chunks = slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "a")
    covered_chunks = slice_audio(
        master, alignment, DEFAULT_HARDWARE, tmp_path / "b", cover_instrumentals=True
    )

    assert not any(c.is_instrumental for c in default_chunks)
    assert len(covered_chunks) > len(default_chunks)


# --------------------------------------------------------------------------- #
# Per-chunk lyric text: only the words actually audible in the chunk
#
# A lyric line frequently straddles a chunk boundary -- either because pass 2
# split a long segment, or because instrumental coverage retiled the timeline.
# Assigning each chunk the FULL text of every overlapping segment prompts H3
# to perform the whole line in BOTH chunks, so the performance drifts away
# from the audio.
#
# Observed on a real render: "There was a time ... so much better now!" ran
# 84.46-91.63s. Chunk 13 (82.04-89.33) held the first 4.9s of it and chunk 14
# (89.33-95.92) the last 2.3s, and both were prompted with the entire line.
# H3 sang all twelve words in each, so the mouth was still on "so much better
# now" at 1:35 -- six seconds after the audio had said it.
#
# Words carry their own timings (AlignedSegment.words), so a chunk can be
# given exactly the words whose timing lands inside it. Chunks tile
# contiguously, so keying on each word's midpoint puts every word in exactly
# one chunk -- no duplication, no dropped words.
# --------------------------------------------------------------------------- #


MAX8_HARDWARE = HardwareProfile(
    name="RTX 4090 24GB (doris), 8s cap", vram_gb=24.0,
    min_chunk_seconds=5.167, max_chunk_seconds=8.0,
)
"""The window the real run config uses -- DEFAULT_HARDWARE allows 15.083s, so
a 12s lyric line would fit in a single chunk there and never straddle a
boundary, which is the case these tests exist to cover."""


def _seg_with_words(index, text, start, end, character="Dianne"):
    """An AlignedSegment whose words are spread evenly across its span."""
    from music_video_maker.contracts import AlignedSegment, WordTiming

    parts = text.split()
    step = (end - start) / len(parts)
    words = tuple(
        WordTiming(word=w, start=start + i * step, end=start + (i + 1) * step)
        for i, w in enumerate(parts)
    )
    return AlignedSegment(
        index=index,
        text=text,
        start=start,
        end=end,
        words=words,
        characters=(character,) if character else (),
    )


def test_a_line_straddling_a_boundary_is_split_between_the_two_chunks(tmp_path):
    """Neither chunk may claim the whole line, and between them they must
    account for every word exactly once."""
    segments = (
        _seg_with_words(0, "one two three four five six seven eight nine ten", 0.0, 12.0),
    )
    alignment = AlignmentResult(segments=segments, track_duration=20.0)
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)

    chunks = slice_audio(
        master, alignment, MAX8_HARDWARE, tmp_path / "chunks", cover_instrumentals=True
    )

    sung = [c for c in chunks if c.text.strip()]
    assert len(sung) >= 2, "a 12s line must span more than one chunk at an 8s max"

    # No chunk repeats the entire line.
    for chunk in sung:
        assert chunk.text.strip() != "one two three four five six seven eight nine ten"

    # Every word appears exactly once across the whole run.
    words = " ".join(c.text for c in chunks).split()
    assert words == ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]


def test_each_word_lands_in_the_chunk_that_actually_contains_it(tmp_path):
    segments = (_seg_with_words(0, "alpha bravo charlie delta echo foxtrot", 0.0, 12.0),)
    alignment = AlignmentResult(segments=segments, track_duration=20.0)
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)

    chunks = slice_audio(
        master, alignment, MAX8_HARDWARE, tmp_path / "chunks", cover_instrumentals=True
    )

    step = 12.0 / 6
    for i, word in enumerate(["alpha", "bravo", "charlie", "delta", "echo", "foxtrot"]):
        midpoint = (i + 0.5) * step
        owner = next(c for c in chunks if c.start <= midpoint < c.end)
        assert word in owner.text, (
            f"{word!r} (mid {midpoint:.2f}s) missing from chunk {owner.chunk_id}"
        )


def test_a_chunk_holding_no_words_reads_as_instrumental(tmp_path):
    """The tail of a chunk whose words all fall earlier carries no lyric, so
    it must be prompted as instrumental rather than repeating the line."""
    segments = (_seg_with_words(0, "short line here", 0.0, 2.0),)
    alignment = AlignmentResult(segments=segments, track_duration=30.0)
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)

    chunks = slice_audio(
        master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks", cover_instrumentals=True
    )

    later = [c for c in chunks if c.start >= 10.0]
    assert later, "the 30s track must produce chunks past the lyric"
    for chunk in later:
        assert chunk.text == ""
        assert chunk.is_instrumental


def test_segments_without_word_timings_still_get_their_full_text(tmp_path):
    """Word timings are optional on AlignedSegment. With none available there
    is nothing to slice by, so the whole segment text is the honest fallback."""
    segments = (make_aligned_segment(0, "no word timings here", 0.0, 6.0, "Dianne"),)
    alignment = AlignmentResult(segments=segments, track_duration=12.0)
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)

    chunks = slice_audio(
        master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks", cover_instrumentals=True
    )

    assert any("no word timings here" in c.text for c in chunks)


# --------------------------------------------------------------------------- #
# Issue #33 level 3: counterpoint reaches the chunks
# --------------------------------------------------------------------------- #


def test_counterpoint_streams_fold_into_the_chunks_they_overlap(tmp_path):
    """A chunk over a [simultaneously] block carries BOTH simultaneous lyric
    texts and every voice audible in its span -- spine first, so the dominant
    voice keeps the primary slot (#40) and the counterpoint faces still stage
    their reference photos (#33 levels 1-2 multi-reference)."""
    from music_video_maker.alignment import ConcurrentSegment, CounterpointAlignmentResult

    segments = (
        make_aligned_segment(0, "there was a time when i hoped", 0.0, 6.5, "Dianne"),
        make_aligned_segment(1, "the second verse begins here now", 10.0, 16.0, "Dianne"),
    )
    concurrent = ConcurrentSegment(
        index=2,
        text="i know when it's people like you",
        start=0.5,
        end=6.0,
        words=(),
        characters=("Marcus",),
        spine_segment_indices=(0,),
        stream_index=1,
        block_index=0,
    )
    alignment = CounterpointAlignmentResult(
        segments=segments, track_duration=20.0, concurrent_segments=(concurrent,)
    )
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)

    chunks = slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")

    over_block = [c for c in chunks if c.start < 6.0 and c.end > 0.5 and not c.is_instrumental]
    assert over_block, "no chunk covers the counterpoint span"
    for chunk in over_block:
        assert chunk.concurrent_texts == ("i know when it's people like you",)
        assert chunk.concurrent_characters == (("Marcus",),)
        assert chunk.characters[0] == "Dianne", "the spine voice must keep the primary slot"
        assert "Marcus" in chunk.characters, "the counterpoint face must stage its photo"
    # Chunks outside the block carry nothing extra.
    for chunk in chunks:
        if chunk.start >= 6.0 or chunk.end <= 0.5:
            assert chunk.concurrent_texts == ()


def test_plain_alignment_results_leave_chunks_unchanged(tmp_path):
    """A pre-#33 AlignmentResult has no concurrent segments; every chunk's
    counterpoint fields stay empty."""
    alignment = make_alignment_result_normal_song()
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)
    chunks = slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")
    assert all(c.concurrent_texts == () and c.concurrent_characters == () for c in chunks)


# --------------------------------------------------------------------------- #
# Issue #79: leading vocal offset.
#
# H3 starts the mouth at frame 0 of a chunk regardless of where in that chunk
# the voice actually starts, so a chunk prompted with a lyric that begins
# seconds into its own span is out of phase for the whole chunk. Two parts:
#
# * `_log_leading_vocal_offset` (always on): names every voiced chunk whose
#   leading offset exceeds `LEADING_VOCAL_OFFSET_WARN_SECONDS`, on the final
#   post-retiling timeline.
# * `_prefer_vocal_onset` (always on, no config flag): a local, zero-cascade
#   boundary refinement that moves what it safely can toward the onset by
#   transferring whole grid steps between two neighbouring chunks.
#
# _MIN79/_MAX79 are 124/192 frames (5.166667s/8.0s) -- the real "Deathless"
# run's own trained-range window (`eff_min=5.1667s eff_max=8.0s` from the
# issue). Passed as exact fractions of the grid (`124 / 24`, never a rounded
# decimal literal like `5.167`) because `_grid_frames_at_or_above` is exact
# down to the microsecond: a literal a hair above the true trained floor
# quantizes up a whole grid step (124 -> 141), silently changing every
# expected number below.
# --------------------------------------------------------------------------- #

_STEP79 = GRID.step_frames  # 17
_STEP79_S = GRID.frames_to_seconds(_STEP79)  # ~0.708333s
_MIN79 = 124
_MAX79 = 192


def _word_seg(index, text, seg_start, seg_end, word_start, word_end, character="Dianne"):
    """An ``AlignedSegment`` with exactly one word, whose timing can be
    placed anywhere inside (or straddling outside) the segment's own
    ``start``/``end``.

    These tests need to separate two things that are usually the same in
    real data: *where the segment's own span is* (what
    ``_segment_containing`` checks a candidate boundary against) and *where
    the attributed word starts* (what ``_first_prompted_word_onset`` reports
    as the onset). Decoupling them is what lets a single fixture stand in
    for "the alignment's segment boundary sits a little before its first
    clean word," which is plausible in real stable-ts output and is exactly
    the shape issue #79's search-downward refusal needs to exercise.
    """
    return AlignedSegment(
        index=index,
        text=text,
        start=seg_start,
        end=seg_end,
        words=(WordTiming(word=text, start=word_start, end=word_end),),
        characters=(character,) if character else (),
    )


# --- _log_leading_vocal_offset: the report --- #


def test_leading_vocal_offset_warns_above_threshold(caplog):
    seg = _word_seg(0, "late", 6.5, 9.5, 6.5, 9.5)
    piece = slicing_module._Piece(
        members=(seg,), start=5.0, end=11.0, is_split_continuation=False, frame_count=144
    )
    with caplog.at_level(logging.WARNING):
        slicing_module._log_leading_vocal_offset([piece], (seg,))

    assert "issue #79" in caplog.text
    assert "Chunk 0 (5.000-11.000s)" in caplog.text
    assert "starting 1.500s into its own span" in caplog.text
    assert "first word onset 6.500s" in caplog.text
    assert "'late'" in caplog.text


def test_leading_vocal_offset_silent_below_threshold_but_counted(caplog):
    """An offset under the threshold gets no per-chunk WARNING, but still
    counts toward the INFO summary's voiced-chunk total."""
    seg = _word_seg(0, "soon", 5.3, 9.0, 5.3, 9.0)
    piece = slicing_module._Piece(
        members=(seg,), start=5.0, end=11.0, is_split_continuation=False, frame_count=144
    )
    with caplog.at_level(logging.INFO):
        slicing_module._log_leading_vocal_offset([piece], (seg,))

    assert "is prompted to sing starting" not in caplog.text
    assert "1 voiced chunk(s) (1 positive, 0 negative, 0 exactly zero), 0 over the 1.00s " \
        "warning threshold" in caplog.text


def test_leading_vocal_offset_skips_chunks_with_no_prompted_words(caplog):
    """An instrumental piece (no ``members``) has nothing to report and must
    not be counted as a voiced chunk at all."""
    piece = slicing_module._Piece(
        members=(), start=0.0, end=5.0, is_split_continuation=False, frame_count=120
    )
    with caplog.at_level(logging.INFO):
        slicing_module._log_leading_vocal_offset([piece], ())

    assert caplog.text == ""


def test_leading_vocal_offset_all_at_onset_reports_distinctly(caplog):
    """When every voiced chunk already starts at its own first word, the
    summary says so rather than naming a "worst" that doesn't exist."""
    seg = _word_seg(0, "now", 0.0, 3.0, 0.0, 3.0)
    piece = slicing_module._Piece(
        members=(seg,), start=0.0, end=5.0, is_split_continuation=False, frame_count=120
    )
    with caplog.at_level(logging.INFO):
        slicing_module._log_leading_vocal_offset([piece], (seg,))

    assert "all start at their own first prompted word" in caplog.text


def test_leading_vocal_offset_summary_names_the_worst_chunk(caplog):
    seg1 = _word_seg(0, "late", 6.5, 9.5, 6.5, 9.5)
    piece1 = slicing_module._Piece(
        members=(seg1,), start=5.0, end=11.0, is_split_continuation=False, frame_count=144
    )
    seg2 = _word_seg(1, "later", 12.3, 16.0, 12.3, 16.0)
    piece2 = slicing_module._Piece(
        members=(seg2,), start=11.0, end=17.0, is_split_continuation=False, frame_count=144
    )
    with caplog.at_level(logging.INFO):
        slicing_module._log_leading_vocal_offset([piece1, piece2], (seg1, seg2))

    assert "2 voiced chunk(s) (2 positive, 0 negative, 0 exactly zero), 2 over the 1.00s " \
        "warning threshold" in caplog.text
    assert "worst positive is chunk 0 at +1.500s" in caplog.text
    # Only a positive worst exists here -- the summary must not invent one.
    assert "worst negative" not in caplog.text


def test_leading_vocal_offset_summary_names_both_worst_signs(caplog):
    """Issue #79 follow-up: the INFO summary reports both signs, not just
    the (warned-on) positive one, when both are present."""
    seg_pos = _word_seg(0, "late", 6.5, 9.5, 6.5, 9.5)  # offset +1.5s
    piece_pos = slicing_module._Piece(
        members=(seg_pos,), start=5.0, end=11.0, is_split_continuation=False, frame_count=144
    )
    # The word's own start (10.5) is BEFORE the chunk's start (11.0) -- a
    # negative offset: the mouth opens on a word whose audio has already
    # partly gone by.
    seg_neg = _word_seg(1, "early", 10.5, 14.0, 10.5, 14.0)
    piece_neg = slicing_module._Piece(
        members=(seg_neg,), start=11.0, end=17.0, is_split_continuation=False, frame_count=144
    )

    with caplog.at_level(logging.INFO):
        slicing_module._log_leading_vocal_offset([piece_pos, piece_neg], (seg_pos, seg_neg))

    assert "2 voiced chunk(s) (1 positive, 1 negative, 0 exactly zero)" in caplog.text
    assert "worst positive is chunk 0 at +1.500s" in caplog.text
    assert "worst negative is chunk 1 at -0.500s" in caplog.text


def test_leading_vocal_offset_never_warns_on_negative_offset(caplog):
    """However large a negative offset is, it must never trigger the
    per-chunk WARNING -- only the positive side is warned on. Measured: the
    worst negative offset on "Deathless" is -0.707s and none reaches -1.0s,
    so a negative-side warning at any threshold comparable to
    LEADING_VOCAL_OFFSET_WARN_SECONDS would never fire on the only corpus
    there is to calibrate it against."""
    # Word spans 3.0-9.0 (midpoint 6.0, inside the chunk's [5.0, 11.0) span)
    # but STARTS at 3.0 -- 2.0s before the chunk itself starts.
    seg = _word_seg(0, "long word", 3.0, 9.0, 3.0, 9.0)
    piece = slicing_module._Piece(
        members=(seg,), start=5.0, end=11.0, is_split_continuation=False, frame_count=144
    )

    with caplog.at_level(logging.WARNING):
        slicing_module._log_leading_vocal_offset([piece], (seg,))

    assert caplog.text == ""


# --- _prefer_vocal_onset: the boundary refinement --- #


def test_prefer_vocal_onset_moves_boundary_toward_the_onset():
    """Happy path: capacity and offset both allow the full move, and there
    is nothing in the way -- the boundary lands exactly at the onset."""
    seg = _word_seg(0, "word", 7.375, 11.0, 7.375, 11.0)
    boundaries = [(0.0, 141, False), (141 / 24, 158, False)]

    result = slicing_module._prefer_vocal_onset(
        boundaries, (seg,), frozenset(), _MIN79, _MAX79, _MAX79, GRID
    )

    assert result[0] == (pytest.approx(0.0), 175, False)
    assert result[1][1] == 124
    assert result[1][0] == pytest.approx(7.291666667, abs=1e-6)


def test_prefer_vocal_onset_refuses_when_predecessor_has_no_headroom(caplog):
    """The preceding chunk is already at its own ceiling (192 frames, the
    8.0s max) -- there are no frames left to give it, so the pair is
    refused entirely and nothing changes."""
    seg = _word_seg(0, "word", 9.5, 12.5, 9.5, 12.5)
    boundaries = [(0.0, 192, False), (8.0, 158, False)]

    with caplog.at_level(logging.INFO):
        result = slicing_module._prefer_vocal_onset(
            boundaries, (seg,), frozenset(), _MIN79, _MAX79, _MAX79, GRID
        )

    assert result == boundaries
    # Issue #79 follow-up: the 1.5s offset clears the warning threshold, so
    # the decline is logged naming the blocking constraint.
    assert "chunk 1's 1.500s offset was not reduced" in caplog.text
    assert "the preceding chunk is already at its 192-frame ceiling" in caplog.text


def test_prefer_vocal_onset_refuses_when_chunk_is_already_at_the_floor(caplog):
    """The chunk with the offset is already at the 124-frame trained floor
    -- it cannot give up any frames without going below the minimum, so the
    pair is refused."""
    seg = _word_seg(0, "word", 7.375, 10.5, 7.375, 10.5)
    boundaries = [(0.0, 141, False), (141 / 24, 124, False)]

    with caplog.at_level(logging.INFO):
        result = slicing_module._prefer_vocal_onset(
            boundaries, (seg,), frozenset(), _MIN79, _MAX79, _MAX79, GRID
        )

    assert result == boundaries
    assert "chunk 1's 1.500s offset was not reduced" in caplog.text
    assert "this chunk is already at the 124-frame trained floor and cannot shrink" in (
        caplog.text
    )


def test_prefer_vocal_onset_refuses_when_either_side_is_pinned(caplog):
    """An honoured ShotLength request's own chunk must never be silently
    nudged -- pinning either the predecessor's or the chunk's own index
    refuses the pair."""
    seg = _word_seg(0, "word", 7.375, 11.0, 7.375, 11.0)
    boundaries = [(0.0, 141, False), (141 / 24, 158, False)]

    for pinned in (frozenset({0}), frozenset({1})):
        caplog.clear()
        with caplog.at_level(logging.INFO):
            result = slicing_module._prefer_vocal_onset(
                boundaries, (seg,), pinned, _MIN79, _MAX79, _MAX79, GRID
            )
        assert result == boundaries
        assert "chunk 1's 1.500s offset was not reduced" in caplog.text
        assert "boundary 1 is pinned by an honoured shot-length request" in caplog.text


def test_prefer_vocal_onset_uses_the_filler_ceiling_for_an_instrumental_predecessor():
    """The predecessor here has no aligned segment overlapping it at all --
    an instrumental filler chunk -- so its ceiling is `filler_max_frames`
    (158), not the lyric ceiling `max_frames` (192): only 1 grid step of
    headroom, not 3."""
    seg = _word_seg(0, "word", 7.375, 11.0, 7.375, 11.0)
    boundaries = [(0.0, 141, False), (141 / 24, 158, False)]

    result = slicing_module._prefer_vocal_onset(
        boundaries, (seg,), frozenset(), _MIN79, _MAX79, 158, GRID
    )

    assert result[0] == (pytest.approx(0.0), 158, False)
    assert result[1] == (pytest.approx(141 / 24 + _STEP79_S, abs=1e-6), 141, False)


def test_prefer_vocal_onset_refuses_the_largest_k_and_accepts_a_smaller_clean_one():
    """The segment's own span (7.0-11.0) starts before its attributed word
    (7.375) -- plausible alignment padding. The largest permitted move (2
    grid steps, to 7.292s) lands inside that span and is refused; 1 grid
    step (to 6.583s) lands in the gap before it and is accepted."""
    seg = _word_seg(0, "word", 7.0, 11.0, 7.375, 11.0)
    boundaries = [(0.0, 141, False), (141 / 24, 158, False)]

    result = slicing_module._prefer_vocal_onset(
        boundaries, (seg,), frozenset(), _MIN79, _MAX79, _MAX79, GRID
    )

    assert result[0] == (pytest.approx(0.0), 158, False)
    assert result[1] == (pytest.approx(141 / 24 + _STEP79_S, abs=1e-6), 141, False)


def test_prefer_vocal_onset_refuses_entirely_when_every_candidate_lands_inside_a_segment(caplog):
    """Same shape as the search-downward case, but the segment's span (6.0-
    11.0) is wide enough to cover every candidate boundary the offset and
    capacity would otherwise permit -- trading the leading-offset defect for
    a mid-utterance cut is not a preference, so nothing moves."""
    seg = _word_seg(0, "word", 6.0, 11.0, 7.375, 11.0)
    boundaries = [(0.0, 141, False), (141 / 24, 158, False)]

    with caplog.at_level(logging.INFO):
        result = slicing_module._prefer_vocal_onset(
            boundaries, (seg,), frozenset(), _MIN79, _MAX79, _MAX79, GRID
        )

    assert result == boundaries
    assert "chunk 1's 1.500s offset was not reduced" in caplog.text
    assert "every candidate boundary step" in caplog.text
    assert "lands inside an aligned segment" in caplog.text


def test_prefer_vocal_onset_declined_below_threshold_is_not_logged(caplog):
    """Below the warning threshold, a declined move is silent -- logging one
    line per candidate under 1.0s would spam a line for every one of the
    ~29 chunks whose offset was never going to be reported anyway."""
    # Same "already at the floor" shape as the dedicated test above, but the
    # offset itself is only 0.5s -- below LEADING_VOCAL_OFFSET_WARN_SECONDS.
    seg = _word_seg(0, "word", 6.375, 10.0, 6.375, 10.0)
    boundaries = [(0.0, 141, False), (141 / 24, 124, False)]

    with caplog.at_level(logging.INFO):
        result = slicing_module._prefer_vocal_onset(
            boundaries, (seg,), frozenset(), _MIN79, _MAX79, _MAX79, GRID
        )

    assert result == boundaries
    assert caplog.text == ""


def test_prefer_vocal_onset_never_moves_more_than_the_offset_even_with_room_to_spare():
    """Offset is 1.0s -- more than 1 grid step (0.708s) but less than 2
    (1.417s) -- while both neighbours have several steps of capacity to
    spare. The move must stop at 1 step, never overshoot toward capacity."""
    seg = _word_seg(0, "word", 6.166667, 9.5, 6.166667, 9.5)
    boundaries = [(0.0, 124, False), (124 / 24, 175, False)]

    result = slicing_module._prefer_vocal_onset(
        boundaries, (seg,), frozenset(), _MIN79, _MAX79, _MAX79, GRID
    )

    assert result[0][1] == 141  # exactly 1 step grown, not 2 or 3
    assert result[1][1] == 158
    assert result[1][0] == pytest.approx(124 / 24 + _STEP79_S, abs=1e-6)
    onset = 6.166667
    assert result[1][0] <= onset + 1e-6, "must never move past the onset it targets"


def test_prefer_vocal_onset_is_local_and_preserves_every_other_boundary():
    """The compensated-transfer property, checked directly: only the moved
    boundary's start and the two adjacent frame counts change. Total frame
    count, every other boundary's start, every other frame count, and every
    continuation flag are byte-identical."""
    seg = _word_seg(0, "word", 7.375, 11.0, 7.375, 11.0)
    b0 = 0.0
    b1 = 141 / 24
    b2 = b1 + 158 / 24
    b3 = b2 + 175 / 24
    boundaries = [(b0, 141, False), (b1, 158, False), (b2, 175, True), (b3, 124, False)]

    result = slicing_module._prefer_vocal_onset(
        boundaries, (seg,), frozenset(), _MIN79, _MAX79, _MAX79, GRID
    )

    assert sum(f for _, f, _ in result) == sum(f for _, f, _ in boundaries)
    # Only boundary 1 (the moved one) and the frame counts either side of it
    # differ; boundaries 0, 2 and 3 -- start, frame count, continuation flag
    # alike -- are exactly what they were.
    assert result[0][0] == pytest.approx(boundaries[0][0])
    assert result[2] == boundaries[2]
    assert result[3] == boundaries[3]
    assert result[1][0] != pytest.approx(boundaries[1][0])


def test_prefer_vocal_onset_noop_on_zero_offset():
    """The chunk's first prompted word already starts at its own start --
    nothing to move toward."""
    seg = _word_seg(0, "word", 5.0, 8.0, 5.0, 8.0)
    boundaries = [(0.0, 141, False), (141 / 24, 158, False)]

    result = slicing_module._prefer_vocal_onset(
        boundaries, (seg,), frozenset(), _MIN79, _MAX79, _MAX79, GRID
    )

    assert result == boundaries


def test_prefer_vocal_onset_noop_on_a_single_boundary():
    result = slicing_module._prefer_vocal_onset(
        [(0.0, 141, False)], (), frozenset(), _MIN79, _MAX79, _MAX79, GRID
    )
    assert result == [(0.0, 141, False)]


# --- _apply_shot_lengths: pinned-index bookkeeping (issue #79 needs it) --- #


def test_apply_shot_lengths_pins_the_honoured_requests_own_index():
    boundaries = [(0.0, 124, False), (124 / 24, 124, False), (248 / 24, 124, False)]
    request = ShotLength(start=124 / 24, length_seconds=124 / 24, source_chunk_id=7)

    _, pinned = slicing_module._apply_shot_lengths(boundaries, [request], _MIN79, _MAX79, GRID)

    assert pinned == frozenset({1})


def test_apply_shot_lengths_pins_nothing_when_the_request_is_refused():
    boundaries = [(0.0, 124, False), (124 / 24, 124, False), (248 / 24, 124, False)]
    request = ShotLength(start=999.0, length_seconds=5.0, source_chunk_id=1)

    _, pinned = slicing_module._apply_shot_lengths(boundaries, [request], _MIN79, _MAX79, GRID)

    assert pinned == frozenset()


# --- End-to-end through _cover_instrumentals: wiring, not just the parts --- #


def test_cover_instrumentals_reports_the_offset_it_cannot_fix(caplog):
    """A gap of 3.0s -- below the 5.167s trained floor -- gets fully
    absorbed by retiling (mirrors ``test_retiling_residue_landing_inside_a_
    segment_is_logged`` above), pulling the following chunk 3.0s earlier
    than the vocal it is prompted with. That chunk is already at the 124-
    frame floor, so `_prefer_vocal_onset` has no frames to give up: the
    boundary does not move, and the full 3.0s offset is reported."""
    seg0 = make_aligned_segment(0, "first line here", 0.0, 5.0, "Dianne")
    seg1 = _word_seg(1, "word", 8.166667, 12.0, 8.166667, 12.0)
    piece0 = slicing_module._Piece(
        members=(seg0,), start=0.0, end=124 / 24, is_split_continuation=False, frame_count=124
    )
    piece1 = slicing_module._Piece(
        members=(seg1,),
        start=8.166667,
        end=8.166667 + 124 / 24,
        is_split_continuation=False,
        frame_count=124,
    )

    with caplog.at_level(logging.WARNING):
        covered = slicing_module._cover_instrumentals(
            [piece0, piece1],
            (seg0, seg1),
            track_duration=20.0,
            eff_min=GRID.frames_to_seconds(_MIN79),
            eff_max=GRID.frames_to_seconds(_MAX79),
            grid=GRID,
        )

    assert covered[1].start == pytest.approx(124 / 24, abs=1e-6)
    assert covered[1].frame_count == 124
    assert "Chunk 1 (5.167-10.333s)" in caplog.text
    assert "starting 3.000s into its own span" in caplog.text
    assert "issue #79" in caplog.text


def test_cover_instrumentals_reduces_a_fixable_offset(caplog):
    """Same shape as above, but this time the chunk carrying the offset has
    3 grid steps of headroom above the floor. `_prefer_vocal_onset` uses
    exactly as much of it as capacity and the offset allow (3 steps, since
    both cap it there), cutting the offset from 3.0s to 0.875s -- below the
    warning threshold, so no per-chunk WARNING fires."""
    seg0 = make_aligned_segment(0, "first line here", 0.0, 5.0, "Dianne")
    seg1 = _word_seg(1, "word", 8.166667, 12.0, 8.166667, 12.0)
    piece0 = slicing_module._Piece(
        members=(seg0,), start=0.0, end=124 / 24, is_split_continuation=False, frame_count=124
    )
    piece1 = slicing_module._Piece(
        members=(seg1,),
        start=8.166667,
        end=8.166667 + 175 / 24,
        is_split_continuation=False,
        frame_count=175,
    )

    with caplog.at_level(logging.INFO):
        covered = slicing_module._cover_instrumentals(
            [piece0, piece1],
            (seg0, seg1),
            track_duration=20.0,
            eff_min=GRID.frames_to_seconds(_MIN79),
            eff_max=GRID.frames_to_seconds(_MAX79),
            grid=GRID,
        )

    assert covered[0].frame_count == 175
    assert covered[1].frame_count == 124
    assert covered[1].start == pytest.approx(7.291666667, abs=1e-6)
    assert "is prompted to sing starting" not in caplog.text
    assert "worst positive is chunk 1 at +0.875s" in caplog.text


def test_cover_instrumentals_does_not_move_a_boundary_pinned_by_a_shot_length():
    """Identical to the fixable case above, but an honoured ShotLength
    request pins chunk 0's own index -- so `_prefer_vocal_onset` must refuse
    to touch the boundary between it and chunk 1, even though it otherwise
    could. An author's explicit length is never silently overridden."""
    seg0 = make_aligned_segment(0, "first line here", 0.0, 5.0, "Dianne")
    seg1 = _word_seg(1, "word", 8.166667, 12.0, 8.166667, 12.0)
    piece0 = slicing_module._Piece(
        members=(seg0,), start=0.0, end=124 / 24, is_split_continuation=False, frame_count=124
    )
    piece1 = slicing_module._Piece(
        members=(seg1,),
        start=8.166667,
        end=8.166667 + 175 / 24,
        is_split_continuation=False,
        frame_count=175,
    )
    request = ShotLength(start=0.0, length_seconds=124 / 24, source_chunk_id=99)

    covered = slicing_module._cover_instrumentals(
        [piece0, piece1],
        (seg0, seg1),
        track_duration=20.0,
        eff_min=GRID.frames_to_seconds(_MIN79),
        eff_max=GRID.frames_to_seconds(_MAX79),
        grid=GRID,
        shot_lengths=[request],
    )

    assert covered[1].start == pytest.approx(124 / 24, abs=1e-6)
    assert covered[1].frame_count == 175


def _write_tone_wav(path: Path, seconds: float) -> Path:
    """A master with real signal in it, so attenuation is measurable.

    The existing helpers write silence, which is fine for timeline assertions
    and useless for anything about level.
    """
    from pydub.generators import Sine

    path.parent.mkdir(parents=True, exist_ok=True)
    tone = Sine(220).to_audio_segment(duration=int(seconds * 1000) + 50)
    tone.export(str(path), format="wav")
    return path


def _stem_dbfs(chunk) -> float:
    from pydub import AudioSegment

    return AudioSegment.from_wav(str(chunk.audio_file)).dBFS


def test_instrumental_audio_gain_is_not_applied_by_default(tmp_path):
    """Issue #73/F26 follow-up: today's behaviour must be untouched.

    Every existing config renders with the master's own audio under every
    chunk, and this knob defaults to leaving that exactly as it is.
    """
    alignment = make_alignment_result_with_gaps()
    master = _write_tone_wav(tmp_path / "master.wav", alignment.track_duration)

    chunks = slice_audio(
        master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks", cover_instrumentals=True
    )

    instrumental = [c for c in chunks if c.is_instrumental]
    assert instrumental, "expected the gap to produce instrumental filler"
    for chunk in instrumental:
        assert _stem_dbfs(chunk) > -20.0, (
            "default must leave an instrumental stem at the master's own level"
        )


def test_instrumental_audio_gain_attenuates_only_instrumental_stems(tmp_path):
    """F26: an instrumental chunk is fed full-level music as lip-sync conditioning.

    Measured on the v8 render of "Deathless": chunk 30 (instrumental, a viewer
    reported the mouth moving through it) sat at -15.2 dB mean, against -16.8 dB
    for a *sung* chunk. H3 is audio-driven, so it animates a mouth for whatever
    it is handed. The prompt cannot win that argument -- issue #73's clause fix
    reduced the effect and did not remove it.

    Attenuation is applied to the instrumental stems only. A voiced stem is the
    lip-sync ground truth and must never be touched.
    """
    alignment = make_alignment_result_with_gaps()
    master = _write_tone_wav(tmp_path / "master.wav", alignment.track_duration)

    loud = slice_audio(
        master, alignment, DEFAULT_HARDWARE, tmp_path / "loud", cover_instrumentals=True
    )
    quiet = slice_audio(
        master,
        alignment,
        DEFAULT_HARDWARE,
        tmp_path / "quiet",
        cover_instrumentals=True,
        instrumental_audio_gain_db=-60.0,
    )

    loud_by_id = {c.chunk_id: c for c in loud}
    for chunk in quiet:
        before = _stem_dbfs(loud_by_id[chunk.chunk_id])
        after = _stem_dbfs(chunk)
        if chunk.is_instrumental:
            assert after < before - 50.0, (
                f"chunk {chunk.chunk_id} is instrumental and should be attenuated"
            )
        else:
            assert after == pytest.approx(before, abs=0.01), (
                f"chunk {chunk.chunk_id} is voiced -- its stem is the lip-sync "
                f"ground truth and must not be touched"
            )


def test_instrumental_audio_gain_preserves_the_timeline_exactly(tmp_path):
    """The audio/video length invariant (issue #20) outranks this knob.

    A stem whose duration moved by a millisecond desyncs its own chunk, so
    attenuation must change level and nothing else.
    """
    alignment = make_alignment_result_with_gaps()
    master = _write_tone_wav(tmp_path / "master.wav", alignment.track_duration)

    loud = slice_audio(
        master, alignment, DEFAULT_HARDWARE, tmp_path / "loud", cover_instrumentals=True
    )
    quiet = slice_audio(
        master,
        alignment,
        DEFAULT_HARDWARE,
        tmp_path / "quiet",
        cover_instrumentals=True,
        instrumental_audio_gain_db=-60.0,
    )

    assert [c.chunk_id for c in loud] == [c.chunk_id for c in quiet]
    for a, b in zip(loud, quiet, strict=True):
        assert (a.start, a.end, a.frame_count) == (b.start, b.end, b.frame_count)
        assert _wav_duration_seconds(a.audio_file) == pytest.approx(
            _wav_duration_seconds(b.audio_file), abs=1e-6
        )


# --------------------------------------------------------------------------- #
# Issue #70 (reopened 2026-08-23), the instrument rather than the preference.
#
# The reopen asked for a depth-threshold preference: prefer a segment edge only
# when a cut would otherwise land near the middle of a phrase. It was built as
# a prototype -- the mirror of `_prefer_vocal_onset`, a compensated grid-step
# transfer moving a boundary *earlier* to the phrase start -- and scored against
# the real 80-chunk "Deathless" timeline, where it **fired 0 times at every
# threshold tried** (1.0s, 2.0s, 2.5s, 3.0s). Clearing a phrase head is
# all-or-nothing -- land short of the segment's start and the cut is still
# mid-utterance, just somewhere else, which is exactly the mistake the first
# #70 snap made -- so it costs 4-6 grid steps of 0.708s, and the chunk that has
# to pay sits at the 124-frame floor in 20 of the 24 cases.
#
# What DOES move the number is the run's own `max_chunk_seconds`. On "Deathless"
# that is set to 8.0s, well under H3's trained ceiling of 15.083s, and raising
# it to 12.0s takes mid-phrase cuts 24 -> 18, cuts deeper than 2.5s 6 -> 3, and
# leading offsets over 1s 4 -> 2, while stopping the two phrases longer than
# 8.0s (9.030s and 8.020s) from being cut at all. So the lever is the ceiling,
# not a preference -- and the instrument below is what makes that visible in one
# `--prepare`: every surviving cut names its depth in SECONDS as well as
# percent, which chunk starts there, and the transfer budget in both directions;
# and separately, once per run, every phrase too long for THIS RUN's ceiling to
# hold whole, distinguishing the case a bigger `max_chunk_seconds` would fix
# from the case nothing can.
# --------------------------------------------------------------------------- #


def _cut_boundary_pieces() -> tuple[list, tuple]:
    """Two pieces whose shared boundary lands well inside the second segment.

    piece0 is 175 frames (7.292s) so it has slack to give; piece1 is 141
    frames and has room to grow. The 1.0s gap is below the trained floor, so
    `_cover_instrumentals` absorbs it and piece1 lands 1.0s early -- inside
    seg1 -- exactly as `test_retiling_residue_landing_inside_a_segment_is_logged`
    sets up.
    """
    seg0 = make_aligned_segment(0, "first line here", 0.0, 7.0, "Dianne")
    seg1 = make_aligned_segment(1, "second line here", 8.5, 14.0, "Dianne")
    piece0_end = 175 / 24
    piece1_true_start = piece0_end + 1.0
    piece0 = slicing_module._Piece(
        members=(seg0,), start=0.0, end=piece0_end, is_split_continuation=False, frame_count=175
    )
    piece1 = slicing_module._Piece(
        members=(seg1,),
        start=piece1_true_start,
        end=piece1_true_start + 141 / 24,
        is_split_continuation=False,
        frame_count=141,
    )
    return [piece0, piece1], (seg0, seg1)


def test_final_boundary_cut_reports_depth_in_seconds_and_the_chunk_that_starts_there(caplog):
    """A percentage cannot be compared across phrases -- 45% of a 9s phrase and
    45% of a 1.5s one are 4.0s and 0.7s of already-sung audio, and only the
    seconds are the quantity a boundary move has to pay for. The warning also
    has to name the chunk that STARTS at the boundary, because that is the
    chunk a viewer report attaches to (measured on "Deathless": every chunk a
    viewer called defective for this mechanism is named by its own start
    boundary, never its end)."""
    pieces, segments = _cut_boundary_pieces()

    with caplog.at_level(logging.WARNING):
        slicing_module._cover_instrumentals(
            pieces,
            segments,
            track_duration=20.0,
            eff_min=DEFAULT_HARDWARE.min_chunk_seconds,
            eff_max=DEFAULT_HARDWARE.max_chunk_seconds,
            grid=GRID,
        )

    assert "Final chunk boundary" in caplog.text
    assert "lands 84.8% through segment index=1" in caplog.text
    # The new parts: depth in seconds, and whose start this is.
    assert "4.667s into" in caplog.text
    assert "chunk 2 starts here" in caplog.text


def test_final_boundary_cut_reports_the_transfer_budget_in_both_directions(caplog):
    """The number that decided issue #70. A preference can only move this
    boundary by transferring whole grid steps between the two chunks either
    side of it, so what matters is how many steps the move costs against how
    many the neighbour actually has. Reporting it turns "this cut survived"
    into "this cut survived because the budget was N and the price was M",
    which is diagnosable in one `--prepare` instead of an afternoon."""
    pieces, segments = _cut_boundary_pieces()

    with caplog.at_level(logging.WARNING):
        slicing_module._cover_instrumentals(
            pieces,
            segments,
            track_duration=20.0,
            eff_min=DEFAULT_HARDWARE.min_chunk_seconds,
            eff_max=DEFAULT_HARDWARE.max_chunk_seconds,
            grid=GRID,
        )

    assert "grid step(s)" in caplog.text
    assert "phrase start" in caplog.text
    assert "phrase end" in caplog.text
    assert "budget" in caplog.text


def test_final_boundary_cut_summary_counts_the_cuts_and_names_the_deepest(caplog):
    pieces, segments = _cut_boundary_pieces()

    with caplog.at_level(logging.INFO):
        slicing_module._cover_instrumentals(
            pieces,
            segments,
            track_duration=20.0,
            eff_min=DEFAULT_HARDWARE.min_chunk_seconds,
            eff_max=DEFAULT_HARDWARE.max_chunk_seconds,
            grid=GRID,
        )

    assert "Mid-phrase boundary cuts: 1 of" in caplog.text
    assert "deepest is chunk 2" in caplog.text


def test_no_mid_phrase_cut_summary_when_every_boundary_is_clean(caplog):
    """The control from `test_no_final_boundary_warning_when_retiling_introduces
    _no_drift`: a zero-residue gap leaves every boundary outside every segment,
    so the summary says so rather than going silent (a silent instrument and a
    broken one look identical)."""
    seg0 = make_aligned_segment(0, "first line here", 0.0, 7.0, "Dianne")
    seg1 = make_aligned_segment(1, "second line here", 12.6, 18.2, "Dianne")
    piece0_end = 175 / 24
    piece1_start = piece0_end + 124 / 24
    piece0 = slicing_module._Piece(
        members=(seg0,), start=0.0, end=piece0_end, is_split_continuation=False, frame_count=175
    )
    piece1 = slicing_module._Piece(
        members=(seg1,),
        start=piece1_start,
        end=piece1_start + 141 / 24,
        is_split_continuation=False,
        frame_count=141,
    )

    with caplog.at_level(logging.INFO):
        slicing_module._cover_instrumentals(
            [piece0, piece1],
            (seg0, seg1),
            track_duration=20.0,
            eff_min=DEFAULT_HARDWARE.min_chunk_seconds,
            eff_max=DEFAULT_HARDWARE.max_chunk_seconds,
            grid=GRID,
        )

    assert "Final chunk boundary" not in caplog.text
    assert "no boundary lands inside an aligned segment" in caplog.text


def test_a_phrase_longer_than_this_run_s_ceiling_names_the_config_that_would_fix_it(
    tmp_path, caplog
):
    """A phrase longer than the run's effective maximum chunk duration cannot be
    held whole by any chunk, so it is cut mid-utterance on every render no matter
    where the boundaries fall. That is a different class of defect from a cut
    that could in principle be moved, and when the phrase still fits inside H3's
    trained range the remedy is a config line, not code.

    Measured on "Deathless", whose ``max_chunk_seconds`` is 8.0 against a trained
    ceiling of 15.083s: segments 24 (9.030s) and 29 (8.020s) are exactly this
    case, and they are the phrases cut by two of the three chunks issue #70's
    reopen was built on. Raising the ceiling to 12.0s stops both from being cut.
    """
    profile = HardwareProfile(
        name="ceiling-8s", vram_gb=24.0, min_chunk_seconds=5.166666666666667,
        max_chunk_seconds=8.0,
    )
    long_segment = make_aligned_segment(0, "a phrase too long to hold", 1.0, 10.5, "Dianne")
    short_segment = make_aligned_segment(1, "a short one", 14.0, 20.0, "Dianne")
    audio = write_silent_wav(tmp_path / "master.wav", seconds=40.0)
    alignment = AlignmentResult(segments=(long_segment, short_segment), track_duration=40.0)

    with caplog.at_level(logging.WARNING):
        slice_audio(audio, alignment, profile, tmp_path / "chunks")

    assert caplog.text.count("cannot be held whole by any chunk") == 1
    assert "segment index=0" in caplog.text
    assert "cut mid-utterance on every render" in caplog.text
    # The actionable half: it fits inside the trained range, so name the lever.
    assert "max_chunk_seconds" in caplog.text


def test_a_phrase_longer_than_the_trained_ceiling_says_no_setting_can_hold_it(
    tmp_path, caplog
):
    """The other branch: past H3's own trained maximum there is no config that
    helps, and saying "raise max_chunk_seconds" would be advice that cannot be
    taken. The lever there is a model with a longer trained context."""
    trained_max_s = GRID.frames_to_seconds(GRID.trained_max_frames)
    long_segment = make_aligned_segment(
        0, "a phrase longer than anything", 1.0, 1.0 + trained_max_s + 1.5, "Dianne"
    )
    short_segment = make_aligned_segment(
        1, "a short one", trained_max_s + 5.0, trained_max_s + 11.0, "Dianne"
    )
    audio = write_silent_wav(tmp_path / "master.wav", seconds=40.0)
    alignment = AlignmentResult(segments=(long_segment, short_segment), track_duration=40.0)

    with caplog.at_level(logging.WARNING):
        slice_audio(audio, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")

    assert caplog.text.count("cannot be held whole by any chunk") == 1
    assert "no max_chunk_seconds setting can hold it" in caplog.text


def test_no_untenable_phrase_warning_when_every_phrase_fits(tmp_path, caplog):
    seg0 = make_aligned_segment(0, "a phrase that fits", 1.0, 7.0, "Dianne")
    seg1 = make_aligned_segment(1, "another that fits", 12.0, 18.0, "Dianne")
    audio = write_silent_wav(tmp_path / "master.wav", seconds=30.0)
    alignment = AlignmentResult(segments=(seg0, seg1), track_duration=30.0)

    with caplog.at_level(logging.WARNING):
        slice_audio(audio, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")

    assert "cannot be held whole by any chunk" not in caplog.text


# --------------------------------------------------------------------------- #
# Timeline-vs-track drift (issue #22)
# --------------------------------------------------------------------------- #


def _chunk(end: float) -> AudioChunk:
    """Minimal chunk for :func:`timeline_track_drift_seconds` -- only ``end``
    (and the fields the dataclass requires) matter to that function."""
    return AudioChunk(chunk_id=0, audio_file=Path("x.wav"), start=0.0, end=end, text="")


def test_drift_is_zero_when_the_timeline_lands_exactly_on_the_track():
    assert timeline_track_drift_seconds((_chunk(29.0),), 29.0) == pytest.approx(0.0)


def test_drift_is_positive_when_the_timeline_overshoots_the_track():
    """The "Deathless" shape: the final tile pads past the end of the song."""
    drift = timeline_track_drift_seconds((_chunk(513.917),), 512.080)
    assert drift == pytest.approx(1.837, abs=1e-3)


def test_drift_is_negative_when_the_timeline_undershoots_the_track():
    """The worse defect for a music video: the muxed master audio outlives
    the video."""
    drift = timeline_track_drift_seconds((_chunk(26.0),), 29.0)
    assert drift == pytest.approx(-3.0)


def test_drift_reads_only_the_last_chunks_end_not_a_sum():
    chunks = (_chunk(10.0), _chunk(20.0), _chunk(29.5))
    assert timeline_track_drift_seconds(chunks, 29.0) == pytest.approx(0.5)


def test_drift_is_zero_for_no_chunks():
    assert timeline_track_drift_seconds((), 29.0) == 0.0


def _slice_song_with_outro(tmp_path, gap):
    seg_start, seg_end = 20.0, 26.0  # 6s segment, already above the trained floor
    track_duration = seg_end + gap
    segment = make_aligned_segment(
        0, "walking through the empty halls tonight", seg_start, seg_end, "Dianne"
    )
    alignment = AlignmentResult(segments=(segment,), track_duration=track_duration)
    audio = write_silent_wav(tmp_path / "master.wav", track_duration)
    chunks = slice_audio(
        audio, alignment, DEFAULT_HARDWARE, tmp_path / "chunks", cover_instrumentals=True
    )
    return chunks, track_duration


@pytest.mark.parametrize("gap", [0.5, 1.0, 3.0, 5.0])
def test_an_outro_shorter_than_one_chunk_is_not_cut_off(tmp_path, gap):
    """The chunk timeline must cover the whole track. A trailing gap shorter
    than the trained floor used to be dropped: ``_plan_frames_run`` refuses a
    sub-floor hole on the promise that a neighbour absorbs it, which holds
    between chunks (the next one re-anchors earlier) and cannot hold at the end,
    where there is no next chunk. The mux's ``-shortest`` then ended the file
    with the video, so the song's own outro was cut out with no error --
    measured: gaps of 1/3/5s after a segment ending at 26.0s all ended at
    26.833s."""
    chunks, track_duration = _slice_song_with_outro(tmp_path, gap)

    assert timeline_track_drift_seconds(chunks, track_duration) >= 0.0


def test_a_short_outro_is_its_own_instrumental_chunk_not_a_stretched_sung_one(tmp_path):
    """The tail is covered by a floor-length instrumental tile run past the end
    of the track, never by growing the last sung chunk into the outro: the
    conditioning audio outranks the prompt (F26), so a sung shot stretched over
    instrumental time mouths over the music. The overshoot is rendered frames
    ``-shortest`` discards, which the Stage 2 drift report names before any GPU
    time -- the same trade a short final voiced remainder already makes."""
    chunks, track_duration = _slice_song_with_outro(tmp_path, 3.0)

    # Before the fix this song tiled as exactly these three chunks and stopped
    # at 26.833s: two lead-in fillers and the sung chunk at the 158 frames its
    # 6s segment rounds up to. None of them may move or grow.
    assert [(c.frame_count, c.is_instrumental) for c in chunks[:-1]] == [
        (243, True), (243, True), (158, False)
    ]
    outro = chunks[-1]
    assert outro.start == pytest.approx(chunks[-2].end)
    assert outro.is_instrumental
    assert outro.frame_count == GRID.clamp_to_trained(0)
    assert outro.start < track_duration < outro.end


def test_a_sub_frame_residue_at_the_end_adds_no_chunk(tmp_path):
    """Less than one frame of tail cannot be shown by any video, so it is not a
    reason to render a whole extra chunk."""
    exact, track_duration = _slice_song_with_outro(tmp_path / "a", 0.0)
    end = exact[-1].end
    segment = make_aligned_segment(
        0, "walking through the empty halls tonight", 20.0, 26.0, "Dianne"
    )
    sliver = end + GRID.frames_to_seconds(1) * 0.4
    alignment = AlignmentResult(segments=(segment,), track_duration=sliver)
    audio = write_silent_wav(tmp_path / "master.wav", sliver)

    chunks = slice_audio(
        audio, alignment, DEFAULT_HARDWARE, tmp_path / "chunks", cover_instrumentals=True
    )

    assert len(chunks) == len(exact)


def test_a_rounding_residue_after_outro_filler_grows_that_filler_not_a_new_chunk(tmp_path):
    """An outro longer than one chunk is tiled as filler, but grid rounding can
    leave a residue after it -- 0.292s here (a 192-frame filler ending at
    24.708s of a 25.0s track), which -shortest used to clip. Stretching
    instrumental filler costs nothing, so it grows by one grid step rather than
    spending a whole 124-frame render on a third of a second."""
    segment = make_aligned_segment(
        0, "walking through the empty halls tonight", 10.0, 16.0, "Dianne"
    )
    alignment = AlignmentResult(segments=(segment,), track_duration=25.0)
    audio = write_silent_wav(tmp_path / "master.wav", 25.0)

    chunks = slice_audio(
        audio, alignment, DEFAULT_HARDWARE, tmp_path / "chunks", cover_instrumentals=True
    )

    assert [(c.frame_count, c.is_instrumental) for c in chunks] == [
        (243, True), (158, False), (209, True)
    ]
    assert 0.0 <= timeline_track_drift_seconds(chunks, 25.0) < GRID.frames_to_seconds(17)


# --------------------------------------------------------------------------- #
# Doubted aligned segments mapped onto chunk ids (issues #96, #92).
#
# The alignment-quality report names SEGMENTS; a render names CHUNKS; slicing
# is the only pass that knows the translation. These tests pin that it is a
# report and nothing more: the same suspect set must leave the timeline, the
# attribution, the text and every fingerprint-bearing field untouched.
# --------------------------------------------------------------------------- #


def _cross_character_alignment():
    segments = (
        make_aligned_segment(0, "his line", 0.0, 2.0, "Marcus"),
        make_aligned_segment(1, "her line", 2.1, 5.0, "Dianne"),
    )
    return AlignmentResult(segments=segments, track_duration=10.0)


def test_a_doubted_segment_is_reported_against_the_chunk_that_renders_it(tmp_path, caplog):
    alignment = _cross_character_alignment()
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)

    with caplog.at_level(logging.WARNING):
        slice_audio(
            master,
            alignment,
            DEFAULT_HARDWARE,
            tmp_path / "chunks",
            suspect_segment_indices={1},
        )

    assert "chunk 0 <- segment(s) [1]" in caplog.text
    assert "issue #96" in caplog.text


def test_a_merge_dropping_a_doubted_segment_says_it_may_not_be_a_merge(tmp_path, caplog):
    # The #92 follow-up: on "Deathless" two of the three chunks the fix acted
    # on dropped words nobody sings, so they were never merges at all.
    alignment = _cross_character_alignment()
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)

    with caplog.at_level(logging.WARNING):
        slice_audio(
            master,
            alignment,
            DEFAULT_HARDWARE,
            tmp_path / "chunks",
            suspect_segment_indices={0},
        )

    assert "chunk 0 <- dropped segment(s) [0]" in caplog.text
    assert "never a merge" in caplog.text


def test_the_merge_warning_names_the_dropped_segment_indices_even_with_no_suspects(
    tmp_path, caplog
):
    # Without the indices an operator cannot cross-reference the merge log
    # against a quality report at all, suspect set or no suspect set.
    alignment = _cross_character_alignment()
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)

    with caplog.at_level(logging.WARNING):
        slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")

    assert "aligned segment(s) [0]" in caplog.text


def test_a_suspect_set_changes_no_chunk_field_at_all(tmp_path):
    # Reports only. Dropping a phantom's words from the attributed singer's
    # prompt is the same right answer whether or not it is a phantom, and a
    # WARNING-grade acoustic finding must never move a timeline.
    alignment = _cross_character_alignment()
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)

    plain = slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "a")
    doubted = slice_audio(
        master,
        alignment,
        DEFAULT_HARDWARE,
        tmp_path / "b",
        suspect_segment_indices={0, 1},
    )

    assert [dataclasses.replace(c, audio_file=Path("x")) for c in plain] == [
        dataclasses.replace(c, audio_file=Path("x")) for c in doubted
    ]


def test_an_empty_suspect_set_logs_nothing_new(tmp_path, caplog):
    alignment = _cross_character_alignment()
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)

    with caplog.at_level(logging.WARNING):
        slice_audio(master, alignment, DEFAULT_HARDWARE, tmp_path / "chunks")

    assert "doubts there is a voice under" not in caplog.text
    assert "dropped segment(s)" not in caplog.text


def test_an_instrumental_chunk_is_never_reported_as_singing_a_doubted_lyric(tmp_path, caplog):
    # A filler chunk has no members and no text; naming it here would be a
    # false positive in the one register that has to stay trustworthy.
    segments = (make_aligned_segment(0, "her line", 20.0, 25.0, "Dianne"),)
    alignment = AlignmentResult(segments=segments, track_duration=40.0)
    master = write_silent_wav(tmp_path / "master.wav", alignment.track_duration)

    with caplog.at_level(logging.WARNING):
        chunks = slice_audio(
            master,
            alignment,
            DEFAULT_HARDWARE,
            tmp_path / "chunks",
            cover_instrumentals=True,
            suspect_segment_indices={0},
        )

    voiced = [c.chunk_id for c in chunks if not c.is_instrumental]
    reported = [
        int(match)
        for record in caplog.records
        if "doubts there is a voice under" in record.getMessage()
        for match in re.findall(r"chunk (\d+) <- segment", record.getMessage())
    ]
    assert reported and set(reported) <= set(voiced)


# --- issue #111: a shot that already reaches the track's end never absorbs past-end filler --- #


def _one_line_track(tmp_path, seconds: float):
    from pydub import AudioSegment

    from music_video_maker.contracts import AlignedSegment, AlignmentResult, WordTiming

    audio = tmp_path / "line.wav"
    AudioSegment.silent(duration=round(seconds * 1000)).export(audio, format="wav")
    alignment = AlignmentResult(
        (AlignedSegment(0, "one line", 0.1, 2.5, (WordTiming("one", 0.1, 0.4),)),), seconds
    )
    return audio, alignment


def test_a_shot_reaching_the_tracks_end_is_not_grown_into_the_filler_past_it(tmp_path):
    """A 5.875 s track slices to two 124-frame chunks (the voiced one and a floor-length tile
    run past the end). A 141-frame request at 0 s covers the whole track; it used to swallow
    the tile as "leftover" and render 243 frames, past any envelope ever measured (#111)."""
    from music_video_maker.contracts import HardwareProfile
    from music_video_maker.shot_plan import ShotLength

    audio, alignment = _one_line_track(tmp_path, 141 / 24)
    chunks = slice_audio(
        audio, alignment, HardwareProfile(name="x", vram_gb=24.0), tmp_path / "c",
        cover_instrumentals=True, shot_lengths=[ShotLength(0.0, 141 / 24)],
    )
    assert [(c.start, c.frame_count) for c in chunks] == [(0.0, 141)]


def test_a_shot_short_of_the_tracks_end_grows_only_to_the_end(tmp_path):
    from music_video_maker.contracts import HardwareProfile
    from music_video_maker.shot_plan import ShotLength

    audio, alignment = _one_line_track(tmp_path, 6.5)   # 156 frames of audio
    chunks = slice_audio(
        audio, alignment, HardwareProfile(name="x", vram_gb=24.0), tmp_path / "c",
        cover_instrumentals=True, shot_lengths=[ShotLength(0.0, 124 / 24)],
    )
    assert max(c.frame_count for c in chunks) <= 158
    assert chunks[-1].end >= 6.5 - 1e-6
