"""Propose ``[[alignment_override]]`` spans from vocal energy (issue #104 (c)).

**General form: when the aligner says it cannot vouch for a span, the next question is where
the voice actually is, and the audio can answer it without the aligner.** "life forevermore"
desynced at 7:19 in two renders of "Deathless" while the aligner's own report flagged it ("won"
at 0.02). The fix that already exists is ``[[alignment_override]]`` (#42), once someone knows
the right times; on 2026-10-07 they were estimated by hand from singing-band energy. This does
the same estimate, so the person starts from a proposal instead of a waveform.

For every aligned segment where at least ``share`` of the words scored under
:data:`~music_video_maker.alignment_quality.LOW_WORD_CONFIDENCE` (the #104 (a) rule, applied
per segment), it

1. bounds the search by the **confident** segments either side (their placements are the
   evidence this trusts; the song's start and end where there is none);
2. finds the voiced runs inside those bounds: 50 ms frames at or above a level gate
   :data:`GATE_BELOW_MEDIAN_DB` under the median level of the confident segments (the same
   gate #80 uses, which is self-calibrating per track rather than an absolute floor), with
   gaps under :data:`MERGE_GAP_SECONDS` closed and runs under :data:`MIN_RUN_SECONDS` dropped;
3. proposes the run that overlaps the placed span most, or failing any overlap the nearest.

What it will not do, each by design:

* **apply anything.** The output is TOML to paste after listening; nothing reads it back.
* **split a run of several unverified segments.** Energy says where a voice is, not where one
  line ends and the next begins; two adjacent unverified segments are reported as a run with
  the voiced spans found, and the person divides them.
* **invent a span** where the bounds hold no voice: that is reported, and is itself evidence
  (a phantom lyric, #71/#102, looks exactly like this).

Point it at the isolated vocal stem when there is one (#25): on the full mix a loud
instrumental passage clears the gate as easily as a voice. Uncalibrated: one hand-made case
(2026-10-07) is the only comparison, so read a proposal as "listen here", never as a time.
"""

from __future__ import annotations

import argparse
import logging
import statistics
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from music_video_maker.alignment_quality import (
    LOW_WORD_CONFIDENCE,
    AlignmentQualityReport,
    decode_to_mono_16khz_args,
)
from music_video_maker.contracts import AlignmentResult
from music_video_maker.voicing import PcmAudio, load_mono_pcm16, span_level_dbfs

logger = logging.getLogger(__name__)

FRAME_SECONDS = 0.05
GATE_BELOW_MEDIAN_DB = 15.0
"""A frame is voiced at or above the confident segments' median level minus this (#80's gate)."""
MERGE_GAP_SECONDS = 0.30
"""A silence shorter than this inside a run is a breath, not a boundary."""
MIN_RUN_SECONDS = 0.30
"""A voiced run shorter than this is a click or a consonant, not a line."""
DEFAULT_SHARE = 0.5
"""Share of a segment's words under the confidence floor that makes it unverified (#104 a)."""


@dataclass(frozen=True)
class Proposal:
    segment_index: int | None
    """The segment to override, or ``None`` for a run of several (never split by guess)."""
    run: tuple[int, ...]
    text: str
    placed_start: float
    placed_end: float
    bound_start: float
    bound_end: float
    start: float | None
    end: float | None
    voiced_runs: tuple[tuple[float, float], ...]
    note: str


def _unverified(alignment: AlignmentResult, report: AlignmentQualityReport,
                share: float) -> set[int]:
    by_segment: dict[int, list[float]] = {}
    for w in report.word_confidences:
        by_segment.setdefault(w.segment_index, []).append(w.probability)
    out = set()
    for seg in alignment.segments:
        probs = by_segment.get(seg.index, [])
        if probs and sum(p < LOW_WORD_CONFIDENCE for p in probs) / len(probs) >= share:
            out.add(seg.index)
    return out


def voiced_runs(audio: PcmAudio, lo: float, hi: float, gate_db: float
                ) -> list[tuple[float, float]]:
    """The voiced runs in ``[lo, hi]`` (shared with :mod:`crammed_lines`, #132)."""
    runs: list[list[float]] = []
    t = lo
    while t + FRAME_SECONDS <= hi + 1e-9:
        if span_level_dbfs(audio, t, t + FRAME_SECONDS) >= gate_db:
            if runs and t - runs[-1][1] < MERGE_GAP_SECONDS:
                runs[-1][1] = t + FRAME_SECONDS
            else:
                runs.append([t, t + FRAME_SECONDS])
        t += FRAME_SECONDS
    return [(round(a, 3), round(b, 3)) for a, b in runs if b - a >= MIN_RUN_SECONDS]


_voiced_runs = voiced_runs  # the pre-#132 private name


def _overlap(r: tuple[float, float], span: tuple[float, float]) -> float:
    return max(0.0, min(r[1], span[1]) - max(r[0], span[0]))


def _distance(r: tuple[float, float], span: tuple[float, float]) -> float:
    return max(r[0] - span[1], span[0] - r[1], 0.0)


def propose(
    alignment: AlignmentResult,
    report: AlignmentQualityReport,
    audio: PcmAudio,
    *,
    share: float = DEFAULT_SHARE,
) -> list[Proposal]:
    """One :class:`Proposal` per unverified segment, or per run of adjacent ones."""
    segments = sorted(alignment.segments, key=lambda s: s.start)
    suspect = _unverified(alignment, report, share)
    if not suspect:
        return []
    confident = [s for s in segments if s.index not in suspect]
    levels = [span_level_dbfs(audio, s.start, s.end) for s in confident]
    levels = [v for v in levels if v != -float("inf")]
    if not levels:
        logger.warning("override_proposals: no confident segment to calibrate the level gate on")
        return []
    gate = statistics.median(levels) - GATE_BELOW_MEDIAN_DB

    proposals = []
    i = 0
    while i < len(segments):
        if segments[i].index not in suspect:
            i += 1
            continue
        j = i
        while j + 1 < len(segments) and segments[j + 1].index in suspect:
            j += 1
        run = segments[i:j + 1]
        lo = segments[i - 1].end if i > 0 else 0.0
        hi = segments[j + 1].start if j + 1 < len(segments) else alignment.track_duration
        voiced = tuple(voiced_runs(audio, lo, hi, gate))
        placed_start, placed_end = run[0].start, run[-1].end
        text = " / ".join(s.text for s in run)
        if len(run) > 1:
            proposals.append(Proposal(
                None, tuple(s.index for s in run), text, placed_start, placed_end, lo, hi,
                None, None, voiced,
                f"{len(run)} consecutive unverified segments; voiced spans {list(voiced)} -- "
                "divide them by ear, energy cannot say where one line ends"))
        elif not voiced:
            proposals.append(Proposal(
                run[0].index, (run[0].index,), text, placed_start, placed_end, lo, hi,
                None, None, voiced,
                "no voice between the confident segments either side: a phantom lyric "
                "(#71/#102) looks exactly like this"))
        else:
            span = (placed_start, placed_end)
            overlapping = any(_overlap(r, span) for r in voiced)
            best = (max(voiced, key=lambda r: _overlap(r, span)) if overlapping
                    else min(voiced, key=lambda r: _distance(r, span)))
            proposals.append(Proposal(
                run[0].index, (run[0].index,), text, placed_start, placed_end, lo, hi,
                best[0], best[1], voiced,
                f"{len(voiced)} voiced span(s) between its neighbours; proposing the "
                f"{'most overlapping' if overlapping else 'nearest'}"))
        i = j + 1
    return proposals


def to_toml(proposals: Sequence[Proposal]) -> str:
    """Pasteable ``[[alignment_override]]`` tables; runs and empty bounds as comments only."""
    out = ["# Proposed by music_video_maker.override_proposals (#104 c) from vocal energy.",
           "# LISTEN to each span before pasting; nothing here has been applied.", ""]
    for p in proposals:
        out.append(f"# placed {p.placed_start:.3f}-{p.placed_end:.3f}, searched "
                   f"{p.bound_start:.3f}-{p.bound_end:.3f}: {p.text!r}. {p.note}")
        if p.segment_index is None:
            out.append(f"# segments {p.run[0]}-{p.run[-1]}: no table written (see above)")
        elif p.start is not None and p.end is not None:
            out += [
                "[[alignment_override]]",
                f"segment_index = {p.segment_index}",
                f"start = {p.start:.3f}",
                f"end = {p.end:.3f}",
                'reason = "proposed from vocal energy (#104 c); listen before trusting it"',
            ]
        out.append("")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - runs the aligner
    """``python -m music_video_maker.override_proposals --config run.toml [--audio STEM]``:
    align the song (Stage 1 only, CPU), then print proposed overrides. Uses the config's
    ``vocal_stem`` when it has one, else the master."""
    import subprocess

    from music_video_maker import cli
    from music_video_maker.config import load_config

    parser = argparse.ArgumentParser(prog="python -m music_video_maker.override_proposals")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--audio", type=Path, default=None,
                        help="the audio to read energy from (default: vocal_stem, else master)")
    parser.add_argument("--share", type=float, default=DEFAULT_SHARE)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s | %(message)s")
    config = load_config(args.config)
    prepared = cli.prepare_timeline(config)
    source = args.audio or config.vocal_stem or config.master_audio
    with tempfile.TemporaryDirectory(prefix="mvm_overrides_") as tmp:
        decoded = Path(tmp) / "mono16k.wav"
        subprocess.run(decode_to_mono_16khz_args(source, decoded), check=True,
                       capture_output=True)
        audio = load_mono_pcm16(decoded)
    from music_video_maker import crammed_lines

    proposals = propose(prepared.alignment, prepared.quality_report, audio, share=args.share)
    proposals += crammed_lines.find_all(prepared.alignment, audio)  # #132, both detectors
    sys.stdout.write(to_toml(proposals))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
