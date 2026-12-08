"""Find a line the aligner crammed onto the previous phrase's tail before a long break (#132).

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
"""

from __future__ import annotations

import logging
import statistics
from collections.abc import Sequence

from music_video_maker.alignment_quality import (
    FINDING_CRAMMED_BEFORE_BREAK,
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


def _word_count(seg: AlignedSegment) -> int:
    return len(seg.words) or len(seg.text.split())


def find_crammed_lines(
    alignment: AlignmentResult,
    audio: PcmAudio,
    *,
    min_silence_s: float = MIN_SILENCE_SECONDS,
    compression: float = MIN_COMPRESSION,
) -> list[Proposal]:
    """One :class:`~music_video_maker.override_proposals.Proposal` per suspect segment."""
    segments = sorted(alignment.segments, key=lambda s: s.start)
    paced = [s for s in segments if _word_count(s) and s.end > s.start]
    if len(paced) < MIN_BASELINE_SEGMENTS:
        return []
    levels = [span_level_dbfs(audio, s.start, s.end) for s in segments]
    levels = [v for v in levels if v != -float("inf")]
    if not levels:
        return []
    gate = statistics.median(levels) - GATE_BELOW_MEDIAN_DB
    median_spw = statistics.median((s.end - s.start) / _word_count(s) for s in paced)
    runs = voiced_runs(audio, 0.0, alignment.track_duration, gate)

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


def crammed_findings(
    segments: Sequence[AlignedSegment], audio: PcmAudio, track_duration: float,
) -> list[Finding]:
    """The alignment-quality report's view of :func:`find_crammed_lines` (WARNING only)."""
    result = AlignmentResult(tuple(segments), track_duration)
    return [
        Finding(
            segment_index=p.segment_index,
            start=p.placed_start,
            end=p.placed_end,
            severity=Severity.WARNING,
            code=FINDING_CRAMMED_BEFORE_BREAK,
            message=(
                f"segment {p.segment_index} ({p.placed_start:.3f}s -> {p.placed_end:.3f}s) "
                f"{p.note}. Proposed (listen first; nothing is moved): [[alignment_override]] "
                f"segment_index = {p.segment_index}, start = {p.start:.3f}, end = {p.end:.3f} "
                "-- or run python -m music_video_maker.override_proposals (issue #132)"),
        )
        for p in find_crammed_lines(result, audio)
    ]
