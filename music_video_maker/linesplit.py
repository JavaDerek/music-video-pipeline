"""Split a finished spoken line at its pauses, so that each piece fits a shot.

**General form: a line longer than a shot is refused at render time, and the fix is the same by
hand every time** -- find a pause, cut there, make it two shots. A shot is at most H3's trained
362 frames less the tail, about 14.6 s of speech (``spokenrender.shot_frames``).

Pauses come from ffmpeg's ``silencedetect``. The line is cut into as few pieces as will fit,
each cut in the middle of a pause, and each piece is trimmed to a short margin of silence at
both ends: the model starts the mouth at frame 0, so leading silence is a mouth moving before the
voice. Nothing is written unless every piece can be.

Authoring-time only: run by hand, imported by nothing in the render path. Stdlib and ffmpeg.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

SubprocessRunner = Callable[[Sequence[str]], "subprocess.CompletedProcess"]

MARGIN_SECONDS = 0.08
"""Silence kept at each end of a piece, so a soft first or last sound is not clipped. Also the
shortest silence asked of ffmpeg, so that a short lead-in is seen and trimmed. Not measured."""
DEFAULT_MAX_SECONDS = 14.5
DEFAULT_MIN_PAUSE = 0.25
DEFAULT_NOISE_DB = -35.0

_DURATION = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_SILENCE = re.compile(r"silence_(start|end):\s*(-?\d+(?:\.\d+)?)")

Span = tuple[float, float]


class LineSplitError(RuntimeError):
    """The line cannot be split as asked."""


def parse_silencedetect(report: str) -> tuple[float, list[Span]]:
    """The input's length and its silences, from ffmpeg's stderr. A silence still open at the
    end of the file is closed there."""
    found = _DURATION.search(report)
    if not found:
        raise LineSplitError("ffmpeg reported no length for the input")
    hours, minutes, seconds = found.groups()
    duration = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    silences: list[Span] = []
    start = None
    for kind, value in _SILENCE.findall(report):
        at = min(max(float(value), 0.0), duration)
        if kind == "start":
            start = at
        elif start is not None:
            silences.append((start, at))
            start = None
    if start is not None:
        silences.append((start, duration))
    return duration, silences


def choose_pieces(duration: float, silences: Sequence[Span], *, max_seconds: float,
                  min_pause: float = DEFAULT_MIN_PAUSE) -> list[Span]:
    """The ``(start, end)`` of each piece: as few as will fit ``max_seconds`` each. Where more
    than one pause would do, the one nearest an even share of what remains (the middle, when two
    pieces remain) is taken."""
    first, last = 0.0, duration
    for start, end in silences:
        if start <= 0.01:
            first = max(first, end)
        if end >= duration - 0.01:
            last = min(last, start)
    if last <= first:
        raise LineSplitError("no speech found: the whole file is under the noise floor")
    pauses = [(s, e) for s, e in silences if s > first and e < last and e - s >= min_pause]

    # Boundary i is where speech stops before it and resumes after it.
    bounds = [(first, first), *pauses, (last, last)]
    end_of = len(bounds) - 1

    def piece(i: int, j: int) -> Span:
        begin, finish = bounds[i][1], bounds[j][0]
        lead = min(MARGIN_SECONDS, (bounds[i][1] - bounds[i][0]) / 2 if i else first)
        tail = min(MARGIN_SECONDS,
                   (bounds[j][1] - bounds[j][0]) / 2 if j < end_of else duration - last)
        return begin - lead, finish + tail

    def fits(i: int, j: int) -> bool:
        a, b = piece(i, j)
        return b - a <= max_seconds

    # needed[i]: the fewest pieces from boundary i to the end.
    needed: list[float] = [float("inf")] * len(bounds)
    needed[end_of] = 0
    for i in range(end_of - 1, -1, -1):
        needed[i] = min((1 + needed[j] for j in range(i + 1, len(bounds)) if fits(i, j)),
                        default=float("inf"))
    if needed[0] == float("inf"):
        stretches = [f"between {bounds[i][1]:.2f} s and {bounds[i + 1][0]:.2f} s"
                     for i in range(end_of) if not fits(i, i + 1)]
        raise LineSplitError(
            f"no pause of {min_pause:g} s or more {', '.join(stretches)}, and that is longer "
            f"than {max_seconds:g} s; try a shorter --min-pause or a higher --noise-db")

    pieces: list[Span] = []
    i = 0
    while i < end_of:
        remaining = int(needed[i])
        options = [j for j in range(i + 1, len(bounds))
                   if fits(i, j) and needed[j] == remaining - 1]
        target = bounds[i][1] + (last - bounds[i][1]) / remaining
        j = min(options, key=lambda n: abs(sum(bounds[n]) / 2 - target))
        pieces.append(piece(i, j))
        i = j
    return pieces


def build_detect_args(line: Path, *, noise_db: float, min_pause: float) -> list[str]:
    return ["ffmpeg", "-hide_banner", "-nostdin", "-i", str(line), "-af",
            f"silencedetect=noise={noise_db:g}dB:d={min(min_pause, MARGIN_SECONDS):g}",
            "-f", "null", "-"]


def build_piece_args(line: Path, dst: Path, span: Span) -> list[str]:
    return ["ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-i", str(line),
            "-af", f"atrim=start={span[0]:.3f}:end={span[1]:.3f},asetpts=PTS-STARTPTS",
            "-ac", "1", "-ar", "48000", "-c:a", "pcm_s16le", str(dst)]


def _default_runner(args: Sequence[str]) -> subprocess.CompletedProcess:
    return subprocess.run(list(args), capture_output=True, check=False)


def _run(runner: SubprocessRunner, args: Sequence[str], what: str) -> str:
    try:
        result = runner(args)
    except OSError as exc:
        raise LineSplitError(f"{what}: cannot run ffmpeg: {exc}") from exc
    err = result.stderr
    if isinstance(err, bytes):
        err = err.decode(errors="replace")
    if result.returncode != 0:
        raise LineSplitError(f"{what}: {str(err).strip()[-300:]}")
    return str(err)


def split_line(line: Path, out_dir: Path, ids: Sequence[str], *,
               max_seconds: float = DEFAULT_MAX_SECONDS, min_pause: float = DEFAULT_MIN_PAUSE,
               noise_db: float = DEFAULT_NOISE_DB,
               runner: SubprocessRunner | None = None) -> list[Span]:
    """Write ``out_dir/<id>.wav`` for each piece of ``line``, all of them or none."""
    runner = runner or _default_runner
    line, out_dir = Path(line), Path(out_dir)
    if max_seconds <= 0 or min_pause <= 0:
        raise LineSplitError("--max-seconds and --min-pause must be positive")
    if len(set(ids)) != len(ids) or any(not i or Path(i).name != i for i in ids):
        raise LineSplitError(f"--ids must be distinct shot ids, got {list(ids)}")
    if not line.is_file():
        raise LineSplitError(f"cannot read {line}: no such file")
    targets = [out_dir / f"{i}.wav" for i in ids]
    if line.resolve() in [t.resolve() for t in targets]:
        raise LineSplitError(f"a piece would overwrite {line}; choose another --out-dir or id")
    report = _run(runner, build_detect_args(line, noise_db=noise_db, min_pause=min_pause),
                  f"cannot read {line}")
    duration, silences = parse_silencedetect(report)
    pieces = choose_pieces(duration, silences, max_seconds=max_seconds, min_pause=min_pause)
    if len(pieces) != len(ids):
        raise LineSplitError(f"{line} needs {len(pieces)} piece(s) of at most {max_seconds:g} s, "
                             f"but --ids names {len(ids)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir) as scratch:
        written = [Path(scratch) / target.name for target in targets]
        for path, span, target in zip(written, pieces, targets, strict=True):
            _run(runner, build_piece_args(line, path, span), f"cannot write {target}")
        for path, target in zip(written, targets, strict=True):
            path.replace(target)
    return pieces


def main(argv: list[str] | None = None, *, runner: SubprocessRunner | None = None) -> int:
    """``python -m music_video_maker.linesplit LINE.wav --out-dir DIR --ids s1,s2``: exit 0
    written, 2 refused."""
    parser = argparse.ArgumentParser(prog="python -m music_video_maker.linesplit",
                                     description="Split a finished line at its pauses.")
    parser.add_argument("line", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--ids", required=True, help="comma-separated shot ids, one per piece")
    parser.add_argument("--max-seconds", type=float, default=DEFAULT_MAX_SECONDS)
    parser.add_argument("--min-pause", type=float, default=DEFAULT_MIN_PAUSE)
    parser.add_argument("--noise-db", type=float, default=DEFAULT_NOISE_DB)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    ids = args.ids.split(",")
    try:
        pieces = split_line(args.line, args.out_dir, ids, max_seconds=args.max_seconds,
                            min_pause=args.min_pause, noise_db=args.noise_db, runner=runner)
    except LineSplitError as exc:
        sys.stderr.write(f"{exc}\n")
        return 2
    for shot_id, (start, end) in zip(ids, pieces, strict=True):
        sys.stdout.write(f"{shot_id}  start {start:.2f}  end {end:.2f}  "
                         f"seconds {end - start:.2f}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
