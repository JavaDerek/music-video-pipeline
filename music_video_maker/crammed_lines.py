"""Two siblings sharing one gate and one voiced-run search (#132): a line the aligner crammed
onto the previous phrase's tail before a long break, and its mirror image, a held last word
split off and carried across a silence. The second is documented after the first.

Find a line the aligner crammed onto the previous phrase's tail before a long break (#132).

**General form: forced alignment places a line where there is *some* voice, and the decaying
tail of the previous held note is some voice.** If the real singing comes after a long
instrumental break, the line is squeezed into the tail and sits far from where it is sung.
#71 (voice where a lyric is placed) passes, #80 (voice where nothing is placed) passes -- the
break really is silent -- and #104(a) depends on word confidence, which is often high on
exactly these. The tell is conjunctive: the line is compressed against the track's own pace,
*and* the vocal stem goes silent for a long stretch right after it, *and* voice resumes.

For each placed segment this requires all of

1. **compression**: its seconds-per-word is at most ``1 / compression`` of the track's median
2. **a long silence after it**: from the end of the voiced run it sits on (at least its own
   end; that run must end within TAIL_SLACK_SECONDS of it) to the next voiced run is
   MIN_SILENCE_SECONDS or more. Voiced means at or above the median placed-segment level
   minus GATE_BELOW_MEDIAN_DB (#80's gate), found by ``override_proposals.voiced_runs`` --
   the same search #104(c) proposes with, imported, not copied;
3. **voice resumes**, and no other placed segment starts inside the silence (a segment
   placed *in* the silence is #71's phantom, a different finding).

It reports at WARNING and proposes an ``[[alignment_override]]`` span starting at the
resumption. It never moves a timestamp, and it proposes nothing for the segments after it:
they were probably shifted too, and where one line ends and the next begins is for the
operator to say by ear. The line's first half may also be on the *previous* segment's last
words (a held-note tail), so the proposal's note says to check there.

Calibration -- labelled with what it was calibrated on (2026-12-08)
-------------------------------------------------------------------
* **One ~5 min real duet, isolated vocal stem (htdemucs), 45 placed segments.** Median
  placed-segment level -25.0 dBFS, so the gate was -40.0 dBFS; median 0.48 s/word. The true
  case (a 3-word segment at 161.72-162.72 s, the second half of a two-question line, sung at
  about 179.5 s) is 0.33 s/word, **1.44x** compressed -- not the ~2x the issue guessed: the
  track's fast verses (0.19-0.30 s/word) sit above 1.4x too, and its held choruses (0.9-1.5
  s/word) pull the median up. Voice ends at 162.65 s and resumes at 179.85 s: a 17.2 s
  silence, proposal start 179.85 s. Of the 45 segments, only two are followed by a
  silence of at least 4 s that starts where their own voiced run ends (this one, and a held
  final note at 0.33x, i.e. slow, not compressed, before a 22 s break); the next-longest such
  silence is 3.9 s, after a segment at 1.14x. Swept over silence 4/8/12 s and ratio
  1.0/1.3/2.0: the true case fires at every silence value and at ratio 1.0 and 1.3, and
  **not at 2.0** (the issue's guess); nothing else fires at any setting. So
  :data:`MIN_SILENCE_SECONDS` = 8 s and :data:`MIN_COMPRESSION` = 1.3 sit in a flat region
  (silence 4-17 s, ratio below 1.44), chosen as strict as the single positive allows, not
  tuned to a margin. The same holds on three alignments of that track (the cached full run
  and two preview refinements). Seven other segments exceed 1.3x compression (fast verses),
  so the ratio alone discriminates nothing: the silence at the tail of a voiced run does.
* False positives on that track: 0 of 44 other segments. The first draft, without
  :data:`TAIL_SLACK_SECONDS`, fired on seven segments inside the long held phrase that
  precedes the break (they all sit in one unbroken voiced run); the slack rule fixed that.
* Only one positive exists. Neither threshold has seen a second true case, and the sung
  8.5 min corpus the issue names was checked separately (see the commit message / issue
  comment for whether it could be run). Read a finding as "listen here", never as a time.

Mirror image: a held last word carried across a silence (:func:`find_orphaned_held_words`)
-----------------------------------------------------------------------------------------
The aligner splits a line's held last word off, then places it on the *next* line's onset
after a silence. Seen once, on a real duet: segment 10 ends 85.10 s, its last word is held
about 85.2-87.0 s, silence runs to ~90.8 s, and the word was placed alone at 90.40-91.08 s.
For each short placed segment (1..ORPHAN_MAX_WORDS words) it requires all of

1. it is mostly over silence: at most ORPHAN_MAX_VOICED_SHARE of it is voiced (same gate);
2. the voiced run under the *preceding* placed segment's end carries on at least
   MIN_HELD_TAIL_SECONDS past it (the held word);
3. from that run's end to the segment's start is MIN_ORPHAN_GAP_SECONDS or more, with no
   other voiced run and no other placed segment in it.

Finding code ``held_word_orphaned_after_silence`` at WARNING; the proposed span is the
voiced tail right after the preceding segment (``prev.end`` to the run's end). Nothing is
moved. Calibration (2026-12-08), on what it was calibrated on:

* **The same ~5 min real duet, vocal stem, 45 segments, 5 segments of at most 3 words.** The
  true case (segment 11, 1 word, 12 % voiced, preceding voice held 2.05 s past its end, 3.25 s
  of silence before it) fires, proposing 85.10-87.15 s (sung ~85.2-87.0 s). The other four
  short segments are rejected: 24 (93 % voiced), 26 (100 %), 29 (100 %, tail 0.06 s) and 30
  (100 %, tail 0.42 s). 0 false positives of 44. The first detector is unchanged (segment 24
  only). Gap sweep: fires at 1.0, 2.0 and 3.0 s and not at 3.5 s, so 2.0 sits in the flat
  region below the single positive's 3.25 s; every other threshold (0.5 voiced share, 0.5 s
  tail, 3 words) is wide of the nearest negative and was not tuned.
* **A false-positive proxy: a free transcription of another song (not forced alignment, 68
  segments, scored against the full mix, not a stem, so instruments count as voice).**
  The first detector fires on none. This one fires on one segment (a one-word "The" placed
  350.84-352.8 s, 20 s after a voiced segment, voice returning at 352.5 s); that is arguably
  the same shape but on a transcription it proves nothing either way. Lowering the gap to
  0.5 s adds two more there.
* One positive again. Read a finding as "listen here".
"""

from __future__ import annotations

import logging
import statistics
from collections.abc import Sequence

from music_video_maker.alignment_quality import (
    FINDING_CRAMMED_BEFORE_BREAK,
    FINDING_HELD_WORD_ORPHANED,
    Finding,
    Severity,
)
from music_video_maker.contracts import AlignedSegment, AlignmentResult
from music_video_maker.override_proposals import (
    GATE_BELOW_MEDIAN_DB,
    Proposal,
    voiced_runs,
)
from music_video_maker.voicing import PcmAudio, span_level_dbfs

logger = logging.getLogger(__name__)

MIN_SILENCE_SECONDS = 8.0
"""Silence after the line that makes it suspect (calibration in the module docstring)."""
MIN_COMPRESSION = 1.3
"""The track's median s/word must be at least this many times the line's own."""
MIN_BASELINE_SEGMENTS = 5
"""Fewer placed segments than this and "the track's own pace" is not a baseline."""
MIN_WORDS = 2
TAIL_SLACK_SECONDS = 1.0
"""The voiced run under the line may end at most this long after the line's own end; a
longer run means the line sits mid-phrase and the silence belongs to a later segment."""
ORPHAN_MAX_WORDS = 3
"""A held-word orphan is a short segment (a split-off last word or two)."""
ORPHAN_MAX_VOICED_SHARE = 0.5
"""...mostly over vocal-stem silence: at most this share of it is voiced."""
MIN_HELD_TAIL_SECONDS = 0.5
"""The voice must run on at least this long past the preceding segment's end."""
ORPHAN_RUN_SLACK_SECONDS = 0.3
"""The voiced run must already be sounding at the preceding segment's end (this slack)."""
MIN_ORPHAN_GAP_SECONDS = 2.0
"""Silence required between the held tail's end and the orphan's placed start."""


def _word_count(seg: AlignedSegment) -> int:
    return len(seg.words) or len(seg.text.split())


def _context(
    alignment: AlignmentResult, audio: PcmAudio,
) -> tuple[list[AlignedSegment], float, list[tuple[float, float]]] | None:
    """What both detectors share: the segments in time order, #80's voicing gate (median
    placed-segment level minus GATE_BELOW_MEDIAN_DB) and the vocal stem's voiced runs under
    it; ``None`` when there is no baseline to calibrate against."""
    segments = sorted(alignment.segments, key=lambda s: s.start)
    paced = [s for s in segments if _word_count(s) and s.end > s.start]
    if len(paced) < MIN_BASELINE_SEGMENTS:
        return None
    levels = [span_level_dbfs(audio, s.start, s.end) for s in segments]
    levels = [v for v in levels if v != -float("inf")]
    if not levels:
        return None
    gate = statistics.median(levels) - GATE_BELOW_MEDIAN_DB
    return segments, gate, voiced_runs(audio, 0.0, alignment.track_duration, gate)


def find_crammed_lines(
    alignment: AlignmentResult,
    audio: PcmAudio,
    *,
    min_silence_s: float = MIN_SILENCE_SECONDS,
    compression: float = MIN_COMPRESSION,
) -> list[Proposal]:
    """One :class:`~music_video_maker.override_proposals.Proposal` per suspect segment."""
    ctx = _context(alignment, audio)
    if ctx is None:
        return []
    segments, gate, runs = ctx
    paced = [s for s in segments if _word_count(s) and s.end > s.start]
    median_spw = statistics.median((s.end - s.start) / _word_count(s) for s in paced)

    out: list[Proposal] = []
    for seg in segments:
        n = _word_count(seg)
        if n < MIN_WORDS or seg.end <= seg.start:
            continue
        seg_spw = (seg.end - seg.start) / n
        ratio = median_spw / seg_spw
        if ratio < compression:
            continue
        under = [r for r in runs if r[0] < seg.end and r[1] > seg.start]
        if not under:
            continue  # no voice under it at all: #71's finding, not this one
        tail_end = max(seg.end, max(r[1] for r in under))
        if tail_end - seg.end > TAIL_SLACK_SECONDS:
            continue  # voice carries on well past it: the line is mid-phrase, not at a break
        resumed = next((r for r in runs if r[0] >= tail_end), None)
        if resumed is None or resumed[0] - tail_end < min_silence_s:
            continue
        if any(tail_end <= o.start < resumed[0] and o is not seg for o in segments):
            continue  # a segment placed inside the silence: a phantom, not a cram
        silence = resumed[0] - tail_end
        out.append(Proposal(
            seg.index, (seg.index,), seg.text, seg.start, seg.end, tail_end, resumed[1],
            resumed[0], resumed[1], (resumed,),
            f"crammed before a break? {n} word(s) in {seg.end - seg.start:.2f}s "
            f"({seg_spw:.2f}s/word, {ratio:.1f}x faster than this track's median "
            f"{median_spw:.2f}s/word), then {silence:.1f}s of silence on the vocal stem "
            f"({tail_end:.3f}-{resumed[0]:.3f}s) before voice resumes at {resumed[0]:.3f}s. "
            "Check the previous segment's last words too (a held-note tail may carry the "
            "line's first half) and the segments after it, which were probably shifted; "
            "divide by ear"))
    return out


def find_orphaned_held_words(
    alignment: AlignmentResult,
    audio: PcmAudio,
    *,
    min_gap_s: float = MIN_ORPHAN_GAP_SECONDS,
) -> list[Proposal]:
    """The mirror image: a held last word split off and carried across a silence.

    One :class:`~music_video_maker.override_proposals.Proposal` per suspect segment, whose
    ``start``/``end`` span the voiced tail right after the *preceding* segment."""
    ctx = _context(alignment, audio)
    if ctx is None:
        return []
    segments, _gate, runs = ctx
    out: list[Proposal] = []
    for prev, seg in zip(segments, segments[1:], strict=False):
        n = _word_count(seg)
        if not 1 <= n <= ORPHAN_MAX_WORDS or seg.end <= seg.start:
            continue
        own = sum(max(0.0, min(r[1], seg.end) - max(r[0], seg.start)) for r in runs)
        if own / (seg.end - seg.start) > ORPHAN_MAX_VOICED_SHARE:
            continue  # voice under it: placed on something sung, not over silence
        held = next((r for r in runs
                     if r[0] <= prev.end + ORPHAN_RUN_SLACK_SECONDS and r[1] > prev.end), None)
        if held is None or held[1] - prev.end < MIN_HELD_TAIL_SECONDS:
            continue  # voice does not run on past the previous segment: nothing was held
        if seg.start - held[1] < min_gap_s:
            continue  # no real silence between the held tail and this segment
        if any(held[1] < r[1] and r[0] < seg.start - min_gap_s for r in runs):
            continue  # voice between the tail and the segment: the gap is not silent
        if any(held[1] <= o.start < seg.start and o is not seg for o in segments):
            continue  # another segment sits in the gap: a different finding
        start = max(prev.end, held[0])
        tail = held[1] - start
        out.append(Proposal(
            seg.index, (seg.index,), seg.text, seg.start, seg.end, start, held[1],
            start, held[1], ((start, held[1]),),
            f"held word split off and carried across a silence? this {n}-word segment is "
            f"{own / (seg.end - seg.start):.0%} voiced on the vocal stem, but the voice under "
            f"the previous segment ({prev.index}) runs on {tail:.2f}s past its end "
            f"({start:.3f}-{held[1]:.3f}s, a held last word), then {seg.start - held[1]:.1f}s "
            f"of silence before this segment is placed at {seg.start:.3f}s. Listen to "
            f"segment {prev.index}'s last word and this one; the span proposed is the held "
            "voice, to be divided by ear"))
    return out


def find_all(alignment: AlignmentResult, audio: PcmAudio) -> list[Proposal]:
    """Both detectors' proposals, for :mod:`override_proposals`' command line."""
    return find_crammed_lines(alignment, audio) + find_orphaned_held_words(alignment, audio)


def crammed_findings(
    segments: Sequence[AlignedSegment], audio: PcmAudio, track_duration: float,
) -> list[Finding]:
    """The alignment-quality report's view of both detectors (WARNING only)."""
    result = AlignmentResult(tuple(segments), track_duration)
    out = [_finding(p, FINDING_CRAMMED_BEFORE_BREAK) for p in find_crammed_lines(result, audio)]
    out += [_finding(p, FINDING_HELD_WORD_ORPHANED)
            for p in find_orphaned_held_words(result, audio)]
    return out


def _finding(p: Proposal, code: str) -> Finding:
    return Finding(
        segment_index=p.segment_index,
        start=p.placed_start,
        end=p.placed_end,
        severity=Severity.WARNING,
        code=code,
        message=(
            f"segment {p.segment_index} ({p.placed_start:.3f}s -> {p.placed_end:.3f}s) "
            f"{p.note}. Proposed (listen first; nothing is moved): [[alignment_override]] "
            f"segment_index = {p.segment_index}, start = {p.start:.3f}, end = {p.end:.3f} "
            "-- or run python -m music_video_maker.override_proposals (issue #132)"),
    )
