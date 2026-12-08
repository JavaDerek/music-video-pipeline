"""The evidence a run sliced against, saved beside its ``run_state.json`` (issue #117).

**General form: a finding about a finished run is only as good as the evidence it can be traced
to, and evidence re-derived later is evidence about a different run.** Answering "why is the
mouth shut on this half-word?" after a render meant re-aligning by hand and trusting that the
new alignment matched the one the run had used. It need not have: the run knew its word
timings and every join it cut, and threw both away.

Two files, written by every render into the timeline's chunks directory:

* ``alignment.json`` -- every aligned segment and word with its time, and the aligner's own
  ``probability`` where stable-ts reported one (``null`` where it did not; never invented);
* ``joins.json`` -- every chunk join: where it fell, whether it lands inside an aligned segment
  (which, and how deep), whether inside a word by the alignment's own times, and what
  ``check_join_words``' independent transcript heard there when it ran.

Each carries the source audio's path, size and mtime, the provenance rule #93 learnt the hard
way: a measurement artefact that cannot say what it measured asserts a subject it never opened.
Recorded, never read back by the render: nothing here can change what slices or renders.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from music_video_maker.alignment_quality import AlignmentQualityReport
from music_video_maker.contracts import AlignmentResult, AudioChunk
from music_video_maker.join_witness import JoinCheck, chunk_joins

ALIGNMENT_FILENAME = "alignment.json"
JOINS_FILENAME = "joins.json"
SCHEMA_VERSION = 1
_EPS = 1e-6


def _source(audio: Path) -> dict[str, Any]:
    stat = Path(audio).stat()
    return {"audio": str(audio), "size": stat.st_size, "mtime": stat.st_mtime}


def alignment_record(
    alignment: AlignmentResult, quality_report: AlignmentQualityReport | None = None
) -> dict[str, Any]:
    """Every segment and word the run sliced against, with the aligner's confidence."""
    confidence: dict[tuple[int, str, float], float] = {}
    if quality_report is not None:
        for w in quality_report.word_confidences:
            confidence[(w.segment_index, w.word, round(w.start, 6))] = w.probability
    return {
        "track_duration": alignment.track_duration,
        "segments": [
            {
                "index": seg.index,
                "text": seg.text,
                "start": seg.start,
                "end": seg.end,
                "characters": list(seg.characters),
                "words": [
                    {
                        "word": w.word,
                        "start": w.start,
                        "end": w.end,
                        "probability": confidence.get((seg.index, w.word, round(w.start, 6))),
                    }
                    for w in seg.words
                ],
            }
            for seg in alignment.segments
        ],
    }


def join_records(
    chunks: Sequence[AudioChunk],
    alignment: AlignmentResult,
    *,
    join_check: JoinCheck | None = None,
) -> list[dict[str, Any]]:
    """What the run knew about every join, in order."""
    findings = {}
    if join_check is not None:
        findings = {(f.chunk_before, f.chunk_after): f for f in join_check.findings}
    out = []
    for before, after, seconds in chunk_joins(chunks):
        segment = next(
            (s for s in alignment.segments if s.start + _EPS < seconds < s.end - _EPS), None
        )
        word = None
        if segment is not None:
            word = next(
                (w.word for w in segment.words if w.start + _EPS < seconds < w.end - _EPS), None
            )
        finding = findings.get((before, after))
        out.append(
            {
                "chunk_before": before,
                "chunk_after": after,
                "seconds": seconds,
                "inside_segment": segment.index if segment is not None else None,
                "segment_depth_seconds": (
                    round(seconds - segment.start, 6) if segment is not None else None
                ),
                "segment_depth_share": (
                    round((seconds - segment.start) / (segment.end - segment.start), 4)
                    if segment is not None and segment.end > segment.start
                    else None
                ),
                "inside_word": word,
                "witness": (
                    {
                        "heard_word": finding.word,
                        "word_start": finding.word_start,
                        "word_end": finding.word_end,
                        "nearest_pause": finding.suggested_seconds,
                    }
                    if finding is not None
                    else None
                ),
            }
        )
    return out


def _write(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def write_run_evidence(
    chunks_dir: Path,
    *,
    audio: Path,
    alignment: AlignmentResult,
    quality_report: AlignmentQualityReport | None,
    chunks: Sequence[AudioChunk],
    join_check: JoinCheck | None = None,
) -> tuple[Path, Path]:
    """Write ``alignment.json`` and ``joins.json`` into ``chunks_dir`` (atomically)."""
    source = _source(audio)
    head = {"schema_version": SCHEMA_VERSION, "source": source}
    a = _write(
        Path(chunks_dir) / ALIGNMENT_FILENAME,
        {**head, **alignment_record(alignment, quality_report)},
    )
    j = _write(
        Path(chunks_dir) / JOINS_FILENAME,
        {
            **head,
            "join_witness_ran": join_check is not None,
            "joins": join_records(chunks, alignment, join_check=join_check),
        },
    )
    return a, j
