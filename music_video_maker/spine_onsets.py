"""Refine a ``[simultaneously]`` spine line's start to its loudness onset (#129).

**What it fixes.** Forced alignment hands out gap-free word timings, and
``suppress_silence`` can only trim a word's start back to quiet audio. In a
section where a second voice keeps singing while the spine breathes -- or the
spine's own previous note is held into the gap -- the audio is never quiet, so
the first word of the next spine line is given a start glued to the previous
word's end: it absorbs the held note and the breath. On the first real duet
this put three of the spine's four line starts 1.6-1.75 s early (first block)
and 0.6-1.65 s early (second block). The aligner's *end* for those words fell
at or just after the real onset (0-0.7 s after); only the start was stretched
back.

**What it does.** For each spine line's first word only, it reads the loudness
of the stem across ``[previous word's end, this word's end]`` (plus
:data:`END_TOLERANCE`) and looks for the
deepest dip followed by a rise of at least ``rise_db``: the breath before the
line, and the line coming in. If found, the word's start moves there (and its
segment's start, when it is the segment's first word). The window is the whole
of the bound: the start can never move before the previous word's end or to
its own end, so a line can never cross another, and no other word -- inside the
line or out -- is touched. No clear dip, no move.

**Measured** (real duet, vocal stem, two blocks x four spine lines, against
loudness onsets one bar apart -- the separation experiment's for the first
block, read the same way for the second. Loudness agreeing with loudness is
partly by construction; the bar spacing below is the cross-check): mean
absolute error with the ``small`` model 1.29 s -> 0.04 s (8 of 8 moved, worst
0.15 s), with ``base`` 1.30 -> 0.43 s (6 of 8; the two misses are words the
aligner ended *before* the onset, left alone, not made worse), with ``medium``
0.88 -> 0.15 s. Refined starts fall 3.37-3.70 s apart (one bar is 3.5 s); the
aligner's fell 1.34-4.08 s apart. Of 333 aligned words only those spine first
words changed. Opt-in (``refine_spine_onsets``): one song is the whole of the
evidence, and nothing outside a ``[simultaneously]`` spine is in scope.

Stdlib only: loudness is read by decoding the window with ffmpeg to 16 kHz mono
PCM (the reader is injectable, so tests never run ffmpeg).
"""

from __future__ import annotations

import logging
import math
import subprocess
from array import array
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from music_video_maker.contracts import AlignedSegment

logger = logging.getLogger(__name__)

FRAME_HOP = 0.02
"""Seconds between loudness frames; each frame is ``2 * FRAME_HOP`` long and is
read as the time at its centre."""

SAMPLE_RATE = 16000
DEFAULT_RISE_DB = 10.0
"""How far above the dip's floor the level must climb to count as the line
coming in. 6 and 10 dB gave the same result on the real duet; 15 dB missed
some re-entries over a held second voice."""

END_TOLERANCE = 0.1
"""Seconds the search may look past the word's aligned end. On the real duet
one aligner put a whole first word inside the gap, its end exactly on the
onset; the onset is then found just past the end, and the start is placed one
frame before the end (the word keeps a positive length and its end). 0.1,
0.2 and 0.3 s gave identical results there."""

LoudnessReader = Callable[[Path, float, float], Sequence[float]]
"""``(audio_path, start, end) -> dB per frame``: frame ``k`` covers
``[start + k*FRAME_HOP, start + (k+2)*FRAME_HOP)``."""

FfmpegRunner = Callable[[Sequence[str]], "subprocess.CompletedProcess"]


def find_line_onset(
    frames_db: Sequence[float],
    window_start: float,
    *,
    hop: float = FRAME_HOP,
    rise_db: float = DEFAULT_RISE_DB,
) -> float | None:
    """The time at which the level climbs ``rise_db`` above the window's
    deepest dip, or ``None`` when there is no such climb."""
    if len(frames_db) < 3:
        return None
    floor_at = min(range(len(frames_db)), key=frames_db.__getitem__)
    target = frames_db[floor_at] + rise_db
    for k in range(floor_at + 1, len(frames_db)):
        if frames_db[k] >= target:
            return window_start + k * hop + hop
    return None


def _default_runner(args: Sequence[str]) -> subprocess.CompletedProcess:
    return subprocess.run(list(args), capture_output=True, check=False)


def read_loudness_db(
    audio_path: Path,
    start: float,
    end: float,
    *,
    runner: FfmpegRunner | None = None,
) -> list[float]:
    """Frame levels (dBFS) of ``[start, end)`` of ``audio_path``, downmixed to
    mono. Empty on any decode failure -- callers treat that as "no onset"."""
    args = [
        "ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error",
        "-ss", f"{start:.6f}", "-t", f"{max(end - start, 0.0):.6f}",
        "-i", str(audio_path),
        "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "-",
    ]  # fmt: skip
    try:
        proc = (runner or _default_runner)(args)
    except OSError:
        logger.warning("spine onsets: could not run ffmpeg on %s", audio_path, exc_info=True)
        return []
    if proc.returncode != 0:
        logger.warning("spine onsets: ffmpeg exited %s on %s", proc.returncode, audio_path)
        return []
    raw = proc.stdout or b""
    samples = array("h")
    samples.frombytes(raw[: len(raw) - len(raw) % 2])
    hop = int(round(FRAME_HOP * SAMPLE_RATE))
    width = 2 * hop
    frames: list[float] = []
    for i in range(0, len(samples) - width + 1, hop):
        power = sum(s * s for s in samples[i : i + width]) / width / (32768.0 * 32768.0)
        frames.append(10.0 * math.log10(power + 1e-12))
    return frames


@dataclass(frozen=True)
class OnsetMove:
    """One spine line's first word, moved."""

    line_index: int
    word: str
    before: float
    after: float


def refine_line_starts(
    segments: Sequence[AlignedSegment],
    targets: Sequence[tuple[int, int, int]],
    audio_path: Path,
    *,
    reader: LoudnessReader | None = None,
    rise_db: float = DEFAULT_RISE_DB,
) -> tuple[tuple[AlignedSegment, ...], tuple[OnsetMove, ...]]:
    """Move each target word's start to its loudness onset, within bounds.

    ``targets`` are ``(lyric line index, segment index, word offset)`` of each
    spine line's first aligned word. The window for each is
    ``[end of the aligned word before it, its own end + END_TOLERANCE]``;
    with no word before it, it starts at the word's own start (the refinement
    may then only move the start later). The new start is never later than
    one frame before the word's own end, so the word keeps its end and a
    positive length, and no other word moves.
    """
    read = reader or (lambda path, a, b: read_loudness_db(path, a, b))
    flat = [(si, wi) for si, s in enumerate(segments) for wi in range(len(s.words))]
    order = {key: n for n, key in enumerate(flat)}
    out = [list(s.words) for s in segments]
    starts = [s.start for s in segments]
    moves: list[OnsetMove] = []
    for line_index, si, wi in targets:
        n = order.get((si, wi))
        if n is None:
            continue
        word = segments[si].words[wi]
        lo = segments[flat[n - 1][0]].words[flat[n - 1][1]].end if n > 0 else word.start
        lo = min(lo, word.start)
        hi = word.end
        if hi - lo < 3 * FRAME_HOP:
            continue
        reach = hi + END_TOLERANCE
        onset = find_line_onset(read(audio_path, lo, reach), lo, rise_db=rise_db)
        if onset is None or not lo <= onset < reach:
            continue
        onset = min(onset, hi - FRAME_HOP)
        if onset == word.start:
            continue
        out[si][wi] = replace(word, start=onset)
        if wi == 0:
            starts[si] = onset
        moves.append(OnsetMove(line_index, word.word.strip(), word.start, onset))
    refined = tuple(
        replace(s, start=starts[i], words=tuple(out[i])) if out[i] != list(s.words) else s
        for i, s in enumerate(segments)
    )
    return refined, tuple(moves)
