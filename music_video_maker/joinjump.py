"""Face size and position at every chunk join (issue #118).

**General form: when consecutive shots carry the same figure in the same pose, every cut reads
as the figure jumping in size and position for no reason.** A singer looked straight at the
camera through one passage of a hosted-H3 render, and each cut jumped ~100 px of 1280 and
16-20 % in size, because the hosted model follows a frontal reference portrait far more
literally than the local weights did, so every shot came back as the portrait framed slightly
differently. An earlier render of the same passage varied the pose (one shot in profile), and
each cut read as "what she's doing changed" instead.

This measures it: the largest face (YuNet, the #47 gate's detector) in the **last** frame of
chunk N and the **first** frame of chunk N+1, and per join

* ``shift`` -- the face centre's movement, as a fraction of frame width;
* ``size_change`` -- the change in face height, as a fraction of the larger.

A join is a ``jump`` when either exceeds its limit, ``steady`` when both are inside, and
``no_face`` when either side has no detected face (a deliberate cut to a landscape is not a
jump, and an undetected face is not evidence of one).

**The limits are a starting point from one passage, not a calibration.** The jumps a viewer
saw measured ~7.8 % shift and 16-20 % size; a hand-normalised version of the same cuts measured
~0.5 % and ~5 %, which is YuNet's landmark noise at that face size. :data:`SHIFT_LIMIT` (3 %)
and :data:`SIZE_LIMIT` (10 %) sit in the empty interval between them. A flagged join is a
candidate for a human: a cut to a different person, or a deliberate push-in, also moves the
face, and this cannot tell those from the same figure jumping. The remedy is in authoring
(vary the pose or action between consecutive shots of one figure), not here.

Report only, never acted on. Provenance follows ``facescan`` (#93): every row names both files
it read with size and mtime, and the header names the input directory and the limits.
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO

from music_video_maker import faces
from music_video_maker.facescan import discover_chunk_videos

logger = logging.getLogger(__name__)

SHIFT_LIMIT = 0.03
"""Face-centre movement across a join, as a fraction of frame width, above which it is a jump.
Measured: ~7.8 % on the cuts a viewer saw jump, ~0.5 % once normalised by hand (#118)."""
SIZE_LIMIT = 0.10
"""Change in face height across a join, as a fraction of the larger, above which it is a jump.
Measured: 16-20 % on the cuts a viewer saw jump, ~5 % once normalised by hand (#118)."""


@dataclass(frozen=True)
class FaceBox:
    cx: float
    cy: float
    width: float
    height: float
    frame_width: int
    frame_height: int


@dataclass(frozen=True)
class JoinJudgement:
    verdict: str  # "jump" | "steady" | "no_face"
    shift: float | None
    size_change: float | None


def judge(
    before: FaceBox | None,
    after: FaceBox | None,
    *,
    shift_limit: float = SHIFT_LIMIT,
    size_limit: float = SIZE_LIMIT,
) -> JoinJudgement:
    if before is None or after is None:
        return JoinJudgement("no_face", None, None)
    shift = math.hypot(after.cx - before.cx, after.cy - before.cy) / before.frame_width
    larger = max(before.height, after.height)
    size_change = abs(after.height - before.height) / larger if larger else 0.0
    jumped = shift > shift_limit or size_change > size_limit
    return JoinJudgement("jump" if jumped else "steady", shift, size_change)


@dataclass(frozen=True)
class JoinScan:
    before: int
    after: int
    verdict: str
    shift: float | None
    size_change: float | None
    before_path: str
    before_size: int
    before_mtime: str
    after_path: str
    after_size: int
    after_mtime: str


FrameAt = Callable[[Path, str], Path]
"""``frame_at(video, "first" | "last") -> image path``. Injectable, like facescan's extractor."""
Detect = Callable[[Path], "FaceBox | None"]
"""``detect(image) -> the largest face's box, or None``."""


def _mtime(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()


def _chunk_id(path: Path) -> int:
    return int("".join(c for c in path.stem if c.isdigit()))


def scan_joins(
    chunks_dir: Path,
    *,
    frame_at: FrameAt,
    detect: Detect,
    shift_limit: float = SHIFT_LIMIT,
    size_limit: float = SIZE_LIMIT,
) -> list[JoinScan]:
    """Every join between consecutive chunk videos in ``chunks_dir``, by chunk id. Two files
    whose ids are not adjacent are not a join (a slice holds only some chunks), so the pair is
    skipped, never judged."""
    videos = [v.resolve() for v in discover_chunk_videos(Path(chunks_dir))]
    out = []
    for a, b in zip(videos, videos[1:], strict=False):
        if _chunk_id(b) != _chunk_id(a) + 1:
            logger.info("joinjump: chunks %d and %d are not adjacent; no join between them",
                        _chunk_id(a), _chunk_id(b))
            continue
        j = judge(detect(frame_at(a, "last")), detect(frame_at(b, "first")),
                  shift_limit=shift_limit, size_limit=size_limit)
        out.append(JoinScan(_chunk_id(a), _chunk_id(b), j.verdict, j.shift, j.size_change,
                            str(a), a.stat().st_size, _mtime(a),
                            str(b), b.stat().st_size, _mtime(b)))
        if j.verdict == "jump":
            logger.warning("joinjump: chunk %d -> %d jumps: shift %.1f%% of width, size %.1f%%",
                           _chunk_id(a), _chunk_id(b), 100 * (j.shift or 0),
                           100 * (j.size_change or 0))
    return out


FIELDNAMES = ("before", "after", "verdict", "shift", "size_change", "before_path",
              "before_size_bytes", "before_mtime", "after_path", "after_size_bytes",
              "after_mtime")


def write_report(
    joins: Sequence[JoinScan],
    out: TextIO,
    *,
    input_dir: Path,
    shift_limit: float = SHIFT_LIMIT,
    size_limit: float = SIZE_LIMIT,
) -> None:
    out.write("# music_video_maker.joinjump report (#118)\n")
    out.write(f"# input_dir={Path(input_dir).resolve()}\n")
    out.write(f"# shift_limit={shift_limit} size_limit={size_limit} detector=YuNet largest face, "
              "last frame of the earlier chunk vs first frame of the later\n")
    writer = csv.writer(out)
    writer.writerow(FIELDNAMES)
    for j in joins:
        writer.writerow([
            j.before, j.after, j.verdict,
            "" if j.shift is None else f"{j.shift:.4f}",
            "" if j.size_change is None else f"{j.size_change:.4f}",
            j.before_path, j.before_size, j.before_mtime,
            j.after_path, j.after_size, j.after_mtime,
        ])


# --------------------------------------------------------------------------- the real seams


def _default_frame_at(tmp_dir: Path) -> FrameAt:  # pragma: no cover - needs OpenCV + a video
    def frame_at(video: Path, which: str) -> Path:
        cv2 = faces._import_cv2("joinjump", "#118")
        capture = cv2.VideoCapture(str(video))
        try:
            total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0 if which == "first" else max(0, total - 1))
            ok, frame = capture.read()
            if not ok:
                raise faces.FaceDetectionError(f"{video}: could not read its {which} frame")
            path = tmp_dir / f"{video.stem}_{which}.png"
            cv2.imwrite(str(path), frame)
            return path
        finally:
            capture.release()

    return frame_at


def _default_detect(model: Path | None) -> Detect:  # pragma: no cover - needs OpenCV
    def detect(image_path: Path) -> FaceBox | None:
        cv2 = faces._import_cv2("joinjump", "#118")
        image = cv2.imread(str(image_path))
        rows = faces._detect_yunet_faces(cv2, image, faces.resolve_model_path(model),
                                         faces.DEFAULT_SCORE_THRESHOLD)
        row = faces._largest_face(rows)
        if row is None:
            return None
        x, y, w, h = (float(v) for v in row[:4])
        height, width = image.shape[:2]
        return FaceBox(x + w / 2, y + h / 2, w, h, width, height)

    return detect


def main(argv: list[str] | None = None) -> int:
    """``python -m music_video_maker.joinjump CHUNKS_DIR [--out joins.csv]``: exit 0 no jumps,
    1 at least one, 2 nothing to compare."""
    parser = argparse.ArgumentParser(prog="python -m music_video_maker.joinjump",
                                     description="Face size and position at every join (#118).")
    parser.add_argument("chunks_dir", type=Path)
    parser.add_argument("--out", type=Path, default=None, help="CSV report (default: stdout)")
    parser.add_argument("--shift-limit", type=float, default=SHIFT_LIMIT)
    parser.add_argument("--size-limit", type=float, default=SIZE_LIMIT)
    parser.add_argument("--model", type=Path, default=None, help="YuNet weights (default: bundled)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s | %(message)s")
    if len(discover_chunk_videos(args.chunks_dir)) < 2:
        logger.error("joinjump: %s holds fewer than two chunk videos; no join to measure",
                     args.chunks_dir)
        return 2
    with tempfile.TemporaryDirectory(prefix="mvm_joinjump_") as tmp:
        joins = scan_joins(args.chunks_dir, frame_at=_default_frame_at(Path(tmp)),
                           detect=_default_detect(args.model), shift_limit=args.shift_limit,
                           size_limit=args.size_limit)
    if args.out is None:
        write_report(joins, sys.stdout, input_dir=args.chunks_dir,
                     shift_limit=args.shift_limit, size_limit=args.size_limit)
    else:
        with args.out.open("w", encoding="utf-8", newline="") as handle:
            write_report(joins, handle, input_dir=args.chunks_dir,
                         shift_limit=args.shift_limit, size_limit=args.size_limit)
    jumps = sum(j.verdict == "jump" for j in joins)
    logger.info("joinjump: %d join(s), %d jump(s)", len(joins), jumps)
    return 1 if jumps else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
