"""Hook finder: the strongest moments of a song, cut as distinct beat-aligned 9:16 clips (#114).

**General form: a short-form clip has to start on something happening, and six clips that are
one chorus slid along by a bar are one clip.** A finished music video, or only its master
audio, should yield a handful of platform-ready vertical clips, each opening on a strong moment,
each different from the others. This finds them and cuts them; posting and measuring them is
somebody else's job (#114's non-goals).

How, and every step is explainable rather than learned:

1. **Analyse** the master (mono, 16 kHz): an onset envelope from frame-energy flux at 50 frames
   a second; the tempo from the envelope's autocorrelation, with a mild prior around 120 BPM
   (Ellis 2007); beats by dynamic programming over that envelope (Ellis' beat tracker); bars by
   choosing the beat phase whose beats carry the most onset strength (accents fall on the one);
   and a loudness curve.
2. **Propose** candidates that start on a downbeat and run a whole number of bars
   (:data:`BAR_COUNTS`), kept between :data:`MIN_SECONDS` and :data:`MAX_SECONDS`, so each ends
   on a phrase boundary as well as starting on one.
3. **Score** each by :data:`WEIGHTS` over four features a person can check: the onset strength
   in its first two seconds (does something *happen*), its loudness against the track's median,
   the energy rise into it, and whether a vocal enters in its first two seconds (when an
   alignment's word onsets are passed in). It is a pre-filter, not a verdict; real audience data
   decides later.
4. **Pick** greedily by score, refusing any candidate that overlaps an already-picked clip by
   more than :data:`MAX_OVERLAP` of the shorter one -- the guard against near-duplicates.
5. **Render** each 1080x1920: the rendered video centre-cropped when there is one, otherwise the
   cover art (or a plain card) with a waveform; audio loudness-normalised to -14 LUFS, the
   level the major short-form platforms normalise to. A ``manifest.json`` records each clip's
   source times, features, score, file and a stable id.

Stdlib only for the analysis (numpy is an optional extra here, and CI runs without it); ffmpeg
for decoding and rendering, through an injectable runner.

**Not built:** section labels (verse/chorus) -- the all-in-one structure analyser is a heavy
optional dependency #114 names, and nothing here pretends to know what a chorus is; face- or
action-tracked crops (centre crop only); burned-in lyric captions.
"""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import logging
import math
import statistics
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

FPS = 50
"""Onset-envelope frames per second (20 ms hop)."""
BPM_RANGE = (70.0, 180.0)
MIN_SECONDS, MAX_SECONDS = 10.0, 30.0
"""Clip length bounds: short enough for every platform's short-form limit, long enough to land."""
BAR_COUNTS = (4, 6, 8, 12, 16)
"""Whole-bar lengths a clip may run, so it ends on a phrase boundary as well as starting on one."""
MAX_OVERLAP = 0.30
"""Most a picked clip may share with another, as a share of the shorter."""
HOOK_SECONDS = 2.0
"""The window in which something has to happen."""
WEIGHTS = {"hit": 1.0, "loudness": 0.5, "rise": 0.5, "vocal_entry": 1.0}
"""Score = sum of weight x feature. Each feature is roughly unit-scaled (see :func:`candidates`)."""
TARGET_LUFS = -14.0
WIDTH, HEIGHT = 1080, 1920

Runner = Callable[[Sequence[str]], "subprocess.CompletedProcess"]


class HookError(RuntimeError):
    pass


# --------------------------------------------------------------------------- analysis


@dataclass(frozen=True)
class Analysis:
    duration: float
    bpm: float
    beats: tuple[float, ...]
    downbeats: tuple[float, ...]
    beats_per_bar: int
    onset: tuple[float, ...]
    """The onset envelope, one value per 1/FPS s, normalised to mean 1."""
    loudness_db: tuple[float, ...]
    """Frame loudness in dBFS, one value per 1/FPS s."""


def _frames(samples: Sequence[int], rate: int) -> list[float]:
    hop = rate / FPS
    out = []
    n = int(len(samples) / hop)
    for i in range(n):
        lo, hi = int(i * hop), int((i + 1) * hop)
        energy = sum(float(s) * float(s) for s in samples[lo:hi]) / max(1, hi - lo)
        out.append(10 * math.log10(energy / (32768.0 ** 2) + 1e-10))
    return out


def _onset(loud: list[float]) -> list[float]:
    flux = [0.0] + [max(0.0, b - a) for a, b in zip(loud, loud[1:], strict=False)]
    mean = sum(flux) / len(flux) if flux else 0.0
    return [f / mean for f in flux] if mean else flux


def _tempo_period(onset: list[float]) -> int:
    """Beat period in envelope frames: the autocorrelation peak inside BPM_RANGE, weighted by a
    log-Gaussian prior around 120 BPM (one octave wide), which is what keeps 120 from reading
    as 60 or 240."""
    n = len(onset)
    mean = sum(onset) / n
    x = [v - mean for v in onset]
    lo = int(round(FPS * 60.0 / BPM_RANGE[1]))
    hi = int(round(FPS * 60.0 / BPM_RANGE[0]))
    best, best_lag = -math.inf, lo
    for lag in range(lo, hi + 1):
        ac = sum(x[i] * x[i + lag] for i in range(n - lag)) / (n - lag)
        bpm = 60.0 * FPS / lag
        prior = math.exp(-0.5 * (math.log2(bpm / 120.0)) ** 2)
        if ac * prior > best:
            best, best_lag = ac * prior, lag
    return best_lag


def _track_beats(onset: list[float], period: int, tightness: float = 100.0) -> list[int]:
    """Ellis' dynamic-programming beat tracker over the onset envelope."""
    n = len(onset)
    score = list(onset)
    back = [-1] * n
    lo, hi = max(1, period // 2), period * 2
    for t in range(n):
        best, arg = -math.inf, -1
        for p in range(max(0, t - hi), t - lo + 1):
            penalty = tightness * math.log((t - p) / period) ** 2
            if score[p] - penalty > best:
                best, arg = score[p] - penalty, p
        if arg >= 0 and best > 0:
            score[t] = onset[t] + best
            back[t] = arg
    tail = max(range(max(0, n - period), n), key=lambda t: score[t]) if n else 0
    beats = [tail]
    while back[beats[-1]] >= 0:
        beats.append(back[beats[-1]])
    return sorted(beats)


def analyse(samples: Sequence[int], rate: int, *, beats_per_bar: int = 4) -> Analysis:
    """Tempo, beats, bars and curves for mono 16-bit ``samples`` at ``rate``."""
    loud = _frames(samples, rate)
    if len(loud) < FPS * MIN_SECONDS:
        raise HookError(f"{len(samples) / rate:.1f}s of audio is shorter than one clip")
    onset = _onset(loud)
    period = _tempo_period(onset)
    beat_frames = _track_beats(onset, period)
    phase = max(range(beats_per_bar),
                key=lambda k: sum(onset[f] for f in beat_frames[k::beats_per_bar]))
    beats = tuple(f / FPS for f in beat_frames)
    return Analysis(
        duration=len(samples) / rate,
        bpm=60.0 * FPS / period,
        beats=beats,
        downbeats=beats[phase::beats_per_bar],
        beats_per_bar=beats_per_bar,
        onset=tuple(onset),
        loudness_db=tuple(loud),
    )


# --------------------------------------------------------------------------- candidates


@dataclass(frozen=True)
class Candidate:
    start: float
    end: float
    bars: int
    features: dict[str, float] = field(hash=False)
    score: float


def _window(values: Sequence[float], start: float, end: float) -> list[float]:
    return list(values[max(0, int(start * FPS)):max(0, int(end * FPS))])


def candidates(analysis: Analysis, *, vocal_onsets: Sequence[float] = ()) -> list[Candidate]:
    """Every downbeat-to-downbeat window of a whole number of bars within the length bounds."""
    loud = analysis.loudness_db
    median_loud = statistics.median(loud)
    spread = statistics.pstdev(loud) or 1.0
    downbeats = analysis.downbeats
    out = []
    for i, start in enumerate(downbeats):
        for bars in BAR_COUNTS:
            if i + bars >= len(downbeats):
                continue
            end = downbeats[i + bars]
            if not MIN_SECONDS <= end - start <= MAX_SECONDS:
                continue
            head = _window(analysis.onset, start, start + HOOK_SECONDS)
            body = _window(loud, start, end)
            # A rise needs something to rise from: the song's own opening rising out of the
            # silence before the track would win every time (found on a real master).
            before = (_window(loud, start - HOOK_SECONDS, start) if start >= HOOK_SECONDS
                      else [])
            features = {
                "hit": sum(head) / len(head) if head else 0.0,
                "loudness": (statistics.mean(body) - median_loud) / spread,
                "rise": ((statistics.mean(_window(loud, start, start + HOOK_SECONDS) or body)
                          - statistics.mean(before)) / spread) if before else 0.0,
                "vocal_entry": float(any(start <= v < start + HOOK_SECONDS
                                         for v in vocal_onsets)),
            }
            score = sum(WEIGHTS[k] * features[k] for k in WEIGHTS)
            out.append(Candidate(start, end, bars, features, score))
    return out


def pick(cands: Sequence[Candidate], *, count: int = 6) -> list[Candidate]:
    """The best ``count`` candidates no two of which overlap by more than MAX_OVERLAP."""
    chosen: list[Candidate] = []
    for c in sorted(cands, key=lambda c: (-c.score, c.start)):
        ok = all(
            max(0.0, min(c.end, d.end) - max(c.start, d.start))
            <= MAX_OVERLAP * min(c.end - c.start, d.end - d.start) + 1e-9
            for d in chosen
        )
        if ok:
            chosen.append(c)
        if len(chosen) == count:
            break
    return sorted(chosen, key=lambda c: c.start)


# --------------------------------------------------------------------------- rendering


def clip_id(source_sha: str, start: float, end: float) -> str:
    return hashlib.sha1(f"{source_sha}:{start:.3f}:{end:.3f}".encode()).hexdigest()[:12]


def render_args(audio: Path, dst: Path, *, start: float, end: float, video: Path | None,
                art: Path | None) -> list[str]:
    """One 1080x1920 clip: the video centre-cropped, else art (or a card) with a waveform."""
    duration = end - start
    audio_norm = f"loudnorm=I={TARGET_LUFS:g}:TP=-1.5:LRA=11,aresample=48000"
    if video is not None:
        inputs = ["-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(video),
                  "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(audio)]
        graph = (f"[0:v]crop=ih*9/16:ih,scale={WIDTH}:{HEIGHT},setsar=1[v];"
                 f"[1:a]{audio_norm}[a]")
    else:
        background = (["-loop", "1", "-i", str(art)] if art is not None
                      else ["-f", "lavfi", "-i", f"color=c=0x101014:s={WIDTH}x{HEIGHT}"])
        inputs = [*background, "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(audio)]
        graph = (f"[0:v]scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,"
                 f"crop={WIDTH}:{HEIGHT},setsar=1[bg];"
                 f"[1:a]asplit[a0][a1];[a0]showwaves=s={WIDTH}x400:mode=cline:"
                 "colors=white,format=yuva420p[w];[bg][w]overlay=0:1300[v];"
                 f"[a1]{audio_norm}[a]")
    return ["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", graph,
            "-map", "[v]", "-map", "[a]", "-t", f"{duration:.3f}", "-r", "30",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-c:a", "aac",
            "-b:a", "192k", str(dst)]


def _default_runner(args: Sequence[str]) -> subprocess.CompletedProcess:
    return subprocess.run(list(args), capture_output=True, check=False)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load(path: Path, runner: Runner) -> tuple[array.array, int]:
    import wave

    with tempfile.TemporaryDirectory(prefix="mvm_hooks_") as tmp:
        decoded = Path(tmp) / "mono16k.wav"
        result = runner(["ffmpeg", "-y", "-v", "error", "-i", str(path), "-ac", "1",
                         "-ar", "16000", "-c:a", "pcm_s16le", str(decoded)])
        if result.returncode != 0:
            raise HookError(f"could not decode {path}: {result.stderr!r}"[-300:])
        with wave.open(str(decoded), "rb") as handle:
            rate = handle.getframerate()
            samples = array.array("h")
            samples.frombytes(handle.readframes(handle.getnframes()))
    if sys.byteorder == "big":
        samples.byteswap()
    return samples, rate


def main(argv: list[str] | None = None) -> int:
    """``python -m music_video_maker.hooks AUDIO --out-dir D [--video V] [--art IMG]
    [--count 6] [--alignment run_dir/alignment.json]``: exit 0 written, 1 refused."""
    parser = argparse.ArgumentParser(prog="python -m music_video_maker.hooks",
                                     description="Cut beat-aligned 9:16 hooks from a song (#114).")
    parser.add_argument("audio", type=Path, help="the master audio")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--video", type=Path, default=None, help="the rendered video, if any")
    parser.add_argument("--art", type=Path, default=None, help="cover art for audio-only clips")
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--alignment", type=Path, default=None,
                        help="a run's alignment.json (#117): word onsets mark vocal entries")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s | %(message)s")
    runner = _default_runner
    try:
        samples, rate = _load(args.audio, runner)
        analysis = analyse(samples, rate)
    except HookError as exc:
        logger.error("hooks: %s", exc)
        return 1
    vocal_onsets: list[float] = []
    if args.alignment is not None:
        data = json.loads(args.alignment.read_text(encoding="utf-8"))
        vocal_onsets = [seg["start"] for seg in data.get("segments", [])]
    chosen = pick(candidates(analysis, vocal_onsets=vocal_onsets), count=args.count)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    source_sha = _sha256(args.audio)
    clips = []
    for c in chosen:
        cid = clip_id(source_sha, c.start, c.end)
        name = f"hook_{cid}.mp4"
        result = runner(render_args(args.audio, args.out_dir / name, start=c.start, end=c.end,
                                    video=args.video, art=args.art))
        if result.returncode != 0:
            logger.error("hooks: rendering %s failed: %r", name, result.stderr)
            return 1
        clips.append({"id": cid, "file": name, "start": round(c.start, 3),
                      "end": round(c.end, 3), "bars": c.bars, "score": round(c.score, 4),
                      "features": {k: round(v, 4) for k, v in c.features.items()}})
        logger.info("hooks: %s %.2f-%.2f s (%d bars) score %.2f", cid, c.start, c.end, c.bars,
                    c.score)
    (args.out_dir / "manifest.json").write_text(json.dumps({
        "source": {"audio": str(args.audio.resolve()), "sha256": source_sha,
                   "video": str(args.video.resolve()) if args.video else None},
        "bpm": round(analysis.bpm, 2), "beats_per_bar": analysis.beats_per_bar,
        "weights": WEIGHTS, "max_overlap": MAX_OVERLAP, "target_lufs": TARGET_LUFS,
        "clips": clips,
    }, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
