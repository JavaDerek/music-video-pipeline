"""Check an alignment by watching and listening, not by reading timestamps (issue #129).

**General form: a timing judgement belongs to the sense that perceives timing.** Whether a
line lands where it is sung is something an ear settles in one listen and a table of seconds
never settles at all, least of all for a counterpoint strand whose times are *derived*
(spread proportionally across the spine, or placed between ``@on`` anchors) rather than
measured. This module turns an alignment into things a person can play:

* **subtitle files**, SRT and WebVTT: one cue per aligned line, every cue labelled with the
  song time it starts at and who sings it; a spine line inside a ``[simultaneously]`` block
  says ``(spine)``, and a counterpoint cue says ``(proportional)`` or
  ``(anchored, N anchors)``, read straight off ``ConcurrentSegment.placement`` /
  ``anchor_count``. One combined file (``NAME.srt``), plus one file per track
  (``NAME.spine.srt``, ``NAME.counterpoint-1.srt``, ...), plus optional word-by-word karaoke
  cues (``NAME.words.srt``, ``--words``) with the current word in ``[brackets]``;
* **an MP4**: the audio over a plain frame, carrying every track as a **soft** ``mov_text``
  subtitle stream, "All voices" first and on by default. Soft on purpose: the ffmpeg a Mac
  gets from Homebrew has no ``drawtext``, ``subtitles`` or ``ass`` filter (no
  freetype/libass), so nothing here burns text into pixels; ``mov_text`` is a muxer-level
  codec every ffmpeg build has, and QuickTime and VLC both list the tracks in their
  Subtitles menu. An MP4 text track cannot hold two cues at once, so each track is
  *flattened* for the MP4: at every instant one cue holding every line sounding then,
  stacked spine first (:func:`flatten`). The sidecar SRT/VTT files keep one cue per line;
* **a tick WAV** (``--tick``, on by default): the same audio with a short click at the start
  of every line of one strand, so placement can be judged by ear alone.

``--window 2:08-2:45`` cuts all of it to a section; every cue is then timed from the
window's start (so the files line up with the cut MP4 and WAV), while the label keeps the
song time.

The alignment comes either from a saved JSON (``--alignment``: this tool's own
``NAME.alignment.json``, a ``dataclasses.asdict`` dump of a ``CounterpointAlignmentResult``,
or a run's ``alignment.json`` -- that one carries no counterpoint) or from aligning the
lyrics here, through :func:`music_video_maker.alignment.align` itself. ``--placement both``
aligns **once** and places the counterpoint twice, proportionally and from the anchors, so
the two previews differ only in placement. Nothing here changes a timing.

ffmpeg runs as an argv subprocess (no shell) behind an injectable runner; no model is
called except by ``align`` when no alignment JSON is given.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import struct
import subprocess
import sys
import tempfile
import wave
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from music_video_maker import alignment
from music_video_maker.alignment import ConcurrentSegment, CounterpointAlignmentResult
from music_video_maker.contracts import AlignedSegment, AlignmentResult, CastMember, WordTiming

logger = logging.getLogger(__name__)

Runner = Callable[[Sequence[str]], "subprocess.CompletedProcess"]
Window = tuple[float, float]

PLACEMENTS = ("as-written", "proportional", "anchored", "call-and-response")
TICK_CHOICES = ("auto", "counterpoint", "spine", "all", "none")
FRAME_SIZE = "1280x720"
FRAME_COLOUR = "0x1e1e1e"
CLICK_HZ = 1800.0
CLICK_SECONDS = 0.03
CLICK_LEVEL = 0.5
_EPS = 1e-6


class PreviewError(ValueError):
    """An input the preview cannot honour, named so the operator can fix it."""


# --------------------------------------------------------------------------- #
# Cues and tracks
# --------------------------------------------------------------------------- #


def song_clock(seconds: float) -> str:
    """``M:SS.ss``, the form ``--window`` takes, so a label can be typed back as a window."""
    seconds = max(0.0, seconds)
    minutes = int(seconds // 60)
    return f"{minutes}:{seconds - minutes * 60:05.2f}"


@dataclass(frozen=True)
class Cue:
    """One subtitle: preview-clock ``start``/``end``, the words, who, and the song time.

    ``words`` holds the line's words as ``(word, start, end, song_start)`` with preview-clock
    times (clipped to the window; a word outside it is left out) for the karaoke cues;
    ``began_before`` marks a line cut by the window's start, which gets no tick because its
    start is not in the preview.
    """

    start: float
    end: float
    text: str
    label: str
    song_start: float
    words: tuple[tuple[str, float, float, float], ...] = ()
    began_before: bool = False

    @property
    def body(self) -> str:
        return f"{song_clock(self.song_start)} {self.label}\n{self.text}"


@dataclass(frozen=True)
class FlatCue:
    """A stretch during which the same set of cues is sounding (see :func:`flatten`)."""

    start: float
    end: float
    body: str


@dataclass(frozen=True)
class Track:
    """One strand's cues. ``key`` names its files; ``title`` names its MP4 subtitle stream."""

    key: str
    title: str
    cues: tuple[Cue, ...]


def _singers(segment: AlignedSegment) -> str:
    return " & ".join(segment.characters) or "unassigned"


def _placement_note(segment: ConcurrentSegment) -> str:
    if segment.placement == "anchored":
        plural = "anchor" if segment.anchor_count == 1 else "anchors"
        return f"anchored, {segment.anchor_count} {plural}"
    return segment.placement


def _clip(start: float, end: float, window: Window | None) -> tuple[float, float] | None:
    """Preview-clock times for ``[start, end)``, or ``None`` when it misses the window."""
    if window is None:
        return (start, end) if end > start else None
    lo, hi = window
    clipped_start, clipped_end = max(start, lo), min(end, hi)
    if clipped_end - clipped_start <= _EPS:
        return None
    return clipped_start - lo, clipped_end - lo


def _cue(seg: AlignedSegment, label: str, window: Window | None) -> Cue | None:
    times = _clip(seg.start, seg.end, window)
    if times is None:
        return None
    if seg.words:
        timed = [(w.word.strip(), w.start, w.end) for w in seg.words]
    else:
        words = seg.text.split() or [""]
        step = (seg.end - seg.start) / len(words)
        timed = [(w, seg.start + i * step, seg.start + (i + 1) * step) for i, w in enumerate(words)]
    words_in = []
    for word, start, end in timed:
        clipped = _clip(start, end, window)
        if clipped is not None:
            words_in.append((word, clipped[0], clipped[1], start))
    began_before = window is not None and seg.start < window[0] - _EPS
    return Cue(times[0], times[1], seg.text.strip(), label, seg.start,
               tuple(words_in), began_before)


def build_tracks(result: AlignmentResult, window: Window | None = None) -> list[Track]:
    """The spine track, then one track per counterpoint strand.

    A strand is a voice (its stream index and singers), so the same singer's counterpoint in
    two ``[simultaneously]`` blocks is one track, not two.
    """
    concurrent: tuple[ConcurrentSegment, ...] = getattr(result, "concurrent_segments", ())
    in_block = {i for seg in concurrent for i in seg.spine_segment_indices}

    spine_cues = []
    for seg in result.segments:
        cue = _cue(seg, _singers(seg) + (" (spine)" if seg.index in in_block else ""), window)
        if cue is not None:
            spine_cues.append(cue)
    tracks = [Track("spine", "Spine", tuple(spine_cues))]

    strands: dict[tuple[int, tuple[str, ...]], list[ConcurrentSegment]] = {}
    for seg in sorted(concurrent, key=lambda s: (s.start, s.index)):
        strands.setdefault((seg.stream_index, seg.characters), []).append(seg)
    for number, segments in enumerate(strands.values(), start=1):
        cues = []
        for seg in segments:
            cue = _cue(seg, f"{_singers(seg)} ({_placement_note(seg)})", window)
            if cue is not None:
                cues.append(cue)
        placements = sorted({seg.placement for seg in segments})
        title = f"Counterpoint {number}: {_singers(segments[0])} ({'/'.join(placements)})"
        tracks.append(Track(f"counterpoint-{number}", title, tuple(cues)))
    return tracks


def build_word_cues(tracks: Sequence[Track]) -> list[Cue]:
    """Karaoke cues: one per word, showing its line with the current word in ``[brackets]``,
    timed by the aligned word (spine) or the derived word (counterpoint)."""
    out: list[Cue] = []
    for track in tracks:
        for cue in track.cues:
            line = [word for word, _, _, _ in cue.words]
            for position, (_, start, end, song) in enumerate(cue.words):
                shown = " ".join(f"[{w}]" if i == position else w for i, w in enumerate(line))
                out.append(Cue(start, end, shown, cue.label, song))
    return out


def flatten(cues: Sequence[Cue]) -> list[FlatCue]:
    """Overlapping cues as a non-overlapping sequence, for an MP4 text track.

    Every boundary starts a new stretch holding every cue sounding across it, stacked in the
    order given (spine first, as :func:`build_tracks` orders them). Gaps stay gaps, and
    neighbouring stretches with the same text merge.
    """
    edges = sorted({t for cue in cues for t in (cue.start, cue.end)})
    out: list[FlatCue] = []
    for start, end in zip(edges, edges[1:], strict=False):
        if end - start <= _EPS:
            continue
        sounding = [c.body for c in cues if c.start < end - _EPS and c.end > start + _EPS]
        if not sounding:
            continue
        body = "\n".join(sounding)
        if out and out[-1].body == body and abs(out[-1].end - start) <= _EPS:
            out[-1] = FlatCue(out[-1].start, end, body)
        else:
            out.append(FlatCue(start, end, body))
    return out


# --------------------------------------------------------------------------- #
# SRT / WebVTT
# --------------------------------------------------------------------------- #


def _clock(seconds: float, separator: str) -> str:
    millis = max(0, round(seconds * 1000))
    hours, rest = divmod(millis, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    secs, millis = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{separator}{millis:03d}"


def srt_time(seconds: float) -> str:
    return _clock(seconds, ",")


def vtt_time(seconds: float) -> str:
    return _clock(seconds, ".")


def render_srt(cues: Sequence[Cue | FlatCue]) -> str:
    blocks = [
        f"{number}\n{srt_time(cue.start)} --> {srt_time(cue.end)}\n{cue.body}\n"
        for number, cue in enumerate(cues, start=1)
    ]
    return "\n".join(blocks)


def stream_srt(cues: Sequence[Cue]) -> str:
    """SRT text for one MP4 text track: overlapping cues flattened (:func:`flatten`).

    An empty SRT is not a stream ffmpeg can read; one blank instant keeps the track.
    """
    return render_srt(flatten(cues) or [FlatCue(0.0, 0.001, " ")])


def _vtt_escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_vtt(cues: Sequence[Cue | FlatCue]) -> str:
    blocks = [
        f"{vtt_time(cue.start)} --> {vtt_time(cue.end)}\n{_vtt_escape(cue.body)}\n"
        for cue in cues
    ]
    return "WEBVTT\n\n" + "\n".join(blocks)


# --------------------------------------------------------------------------- #
# Ticks
# --------------------------------------------------------------------------- #


def tick_onsets(tracks: Sequence[Track], strand: str) -> list[float]:
    """Preview-clock line starts of ``strand``: ``spine``, ``counterpoint`` (every strand),
    ``all``, ``none``, or a track key such as ``counterpoint-2``.

    A line that began before the window gets no tick: its start is not in the preview.
    """
    if strand == "none":
        return []
    keys = {t.key for t in tracks}
    if strand == "all":
        chosen = keys
    elif strand == "counterpoint":
        chosen = {k for k in keys if k.startswith("counterpoint-")}
    elif strand in keys:
        chosen = {strand}
    else:
        raise PreviewError(
            f"--tick {strand!r}: choose one of spine, counterpoint, all, none, or "
            f"{', '.join(sorted(keys))}"
        )
    onsets = []
    for track in tracks:
        if track.key in chosen:
            onsets.extend(c.start for c in track.cues if not c.began_before)
    return sorted(onsets)


def write_click_track(path: Path, onsets: Sequence[float], duration: float,
                      rate: int = 44100) -> Path:
    """A mono 16-bit WAV of ``duration`` seconds: silence, with a short decaying click at
    each onset. Stdlib only."""
    total = max(0, round(duration * rate))
    samples = [0] * total
    length = round(CLICK_SECONDS * rate)
    peak = CLICK_LEVEL * 32767
    for onset in onsets:
        first = round(onset * rate)
        for i in range(length):
            j = first + i
            if not 0 <= j < total:
                continue
            envelope = math.exp(-5.0 * i / length)
            value = peak * envelope * math.sin(2 * math.pi * CLICK_HZ * i / rate)
            samples[j] = max(-32768, min(32767, samples[j] + round(value)))
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(struct.pack(f"<{total}h", *samples))
    return path


# --------------------------------------------------------------------------- #
# ffmpeg
# --------------------------------------------------------------------------- #


def _seconds(value: float) -> str:
    return f"{value:.3f}"


def mp4_argv(audio: Path, subtitles: Sequence[tuple[Path, str]], out: Path, *,
             start: float, duration: float) -> list[str]:
    """Audio over a plain frame, each ``(srt, title)`` a soft ``mov_text`` stream, the first
    on by default. No text filter anywhere: see the module docstring for why."""
    argv = ["ffmpeg", "-y", "-v", "error", "-nostdin",
            "-f", "lavfi", "-i", f"color=c={FRAME_COLOUR}:s={FRAME_SIZE}:r=10",
            "-ss", _seconds(start), "-t", _seconds(duration), "-i", str(audio)]
    for path, _ in subtitles:
        argv += ["-i", str(path)]
    argv += ["-map", "0:v", "-map", "1:a"]
    for number in range(len(subtitles)):
        argv += ["-map", f"{number + 2}:s"]
    argv += ["-c:v", "libx264", "-preset", "veryfast", "-tune", "stillimage",
             "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-c:s", "mov_text"]
    for number, (_, title) in enumerate(subtitles):
        argv += [f"-metadata:s:s:{number}", f"title={title}",
                 f"-metadata:s:s:{number}", f"handler_name={title}",
                 f"-metadata:s:s:{number}", "language=eng",
                 f"-disposition:s:{number}", "default" if number == 0 else "0"]
    argv += ["-t", _seconds(duration), "-movflags", "+faststart", str(out)]
    return argv


def tick_argv(audio: Path, clicks: Path, out: Path, *, start: float,
              duration: float) -> list[str]:
    """The window of ``audio`` with the click track mixed over it, as 16-bit WAV."""
    return ["ffmpeg", "-y", "-v", "error", "-nostdin",
            "-ss", _seconds(start), "-t", _seconds(duration), "-i", str(audio),
            "-i", str(clicks),
            "-filter_complex", "[0:a][1:a]amix=inputs=2:duration=first:normalize=0[a]",
            "-map", "[a]", "-c:a", "pcm_s16le", str(out)]


def _default_runner(argv: Sequence[str]) -> subprocess.CompletedProcess:
    return subprocess.run(list(argv), capture_output=True, check=False)


def _run(runner: Runner, argv: Sequence[str]) -> None:
    result = runner(argv)
    if result.returncode != 0:
        stderr = result.stderr.decode(errors="replace") if isinstance(result.stderr, bytes) \
            else str(result.stderr)
        raise PreviewError(f"ffmpeg failed writing {argv[-1]}: {stderr.strip()}")


# --------------------------------------------------------------------------- #
# Alignment JSON
# --------------------------------------------------------------------------- #


def save_alignment(result: AlignmentResult, path: Path) -> Path:
    """``dataclasses.asdict`` of the result: the form :func:`load_alignment` reads back."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dataclasses.asdict(result), indent=1), encoding="utf-8")
    return path


def _segment_fields(row: Mapping, position: int) -> dict:
    return {
        "index": int(row.get("index", position)),
        "text": str(row.get("text", "")),
        "start": float(row["start"]),
        "end": float(row["end"]),
        "words": tuple(WordTiming(str(w["word"]), float(w["start"]), float(w["end"]))
                       for w in row.get("words", ())),
        "characters": tuple(str(c) for c in row.get("characters", ())),
        "characters_authored": bool(row.get("characters_authored", False)),
    }


def load_alignment(path: Path) -> AlignmentResult:
    """Read :func:`save_alignment`'s file, a ``dataclasses.asdict`` dump, or a run's
    ``alignment.json``. Counterpoint comes back only when the file holds it."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PreviewError(f"could not read an alignment from {path}: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("segments"), list):
        raise PreviewError(f"{path} holds no 'segments' list")
    segments, concurrent = [], []
    for name, rows in (("segment", payload["segments"]),
                       ("concurrent segment", payload.get("concurrent_segments"))):
        for position, row in enumerate(rows or ()):
            try:
                fields = _segment_fields(row, position)
                if name == "segment":
                    segments.append(AlignedSegment(**fields))
                else:
                    concurrent.append(ConcurrentSegment(
                        **fields,
                        spine_segment_indices=tuple(int(i) for i in
                                                    row.get("spine_segment_indices", ())),
                        stream_index=int(row.get("stream_index", 1)),
                        block_index=int(row.get("block_index", 0)),
                        placement=str(row.get("placement", "proportional")),
                        anchor_count=int(row.get("anchor_count", 0)),
                    ))
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                raise PreviewError(f"{path} {name} {position} is malformed: {exc}") from exc
    duration = payload.get("track_duration")
    duration = float(duration) if duration is not None else max(
        (s.end for s in segments), default=0.0)
    if "concurrent_segments" in payload:
        return CounterpointAlignmentResult(segments=tuple(segments), track_duration=duration,
                                           concurrent_segments=tuple(concurrent))
    return AlignmentResult(segments=tuple(segments), track_duration=duration)


# --------------------------------------------------------------------------- #
# Aligning here
# --------------------------------------------------------------------------- #


class _AlignOnce:
    """Wraps a stable-ts model so the same audio and text are aligned once: the placements
    differ only in counterpoint arithmetic, never in what the aligner heard."""

    def __init__(self, model: object) -> None:
        self._model = model
        self._cache: dict[tuple, object] = {}

    def align(self, audio: str, text: str, **kwargs: object) -> object:
        key = (audio, text, tuple(sorted(kwargs.items())))
        if key not in self._cache:
            self._cache[key] = self._model.align(audio, text, **kwargs)  # type: ignore[attr-defined]
        return self._cache[key]


def align_placements(lyrics: Path, audio: Path, singers: Sequence[str], lead: str, *,
                     placements: Sequence[str] = ("as-written",), model: object | None = None,
                     model_size: str = alignment.DEFAULT_MODEL_SIZE,
                     language: str = alignment.DEFAULT_LANGUAGE,
                     refine_spine_onsets: bool = False) -> dict[str, AlignmentResult]:
    """Align ``lyrics`` to ``audio`` once and place the counterpoint each way asked:
    ``as-written`` (anchors where the file has them), ``proportional`` (anchors ignored) or
    ``anchored`` (refused when the file has no ``@on`` anchor)."""
    from music_video_maker.lyrics import parse_lyrics  # noqa: PLC0415 -- only when aligning

    cast = {name: CastMember(name=name, role="singer", image=Path(f"/nonexistent/{name}.png"))
            for name in singers}
    document = parse_lyrics(lyrics, cast, lead)
    streams = tuple(getattr(document, "counterpoint", ()))
    if "anchored" in placements and not any(s.anchors for s in streams):
        raise PreviewError(f"{lyrics} has no @on anchors, so there is no anchored placement "
                           "to preview; use --placement proportional")
    once = _AlignOnce(model if model is not None else alignment._load_model(model_size))
    results = {}
    for placement in placements:
        if placement not in PLACEMENTS:
            raise PreviewError(f"unknown placement {placement!r}")
        chosen = (tuple(dataclasses.replace(s, anchors=()) for s in streams)
                  if placement == "proportional" else streams)
        mode = "call-and-response" if placement == "call-and-response" else "proportional"
        results[placement] = alignment.align(audio, list(document), model=once,
                                             model_size=model_size, language=language,
                                             counterpoint=chosen,
                                             counterpoint_placement=mode,
                                             refine_spine_onsets=refine_spine_onsets)
    return results


# --------------------------------------------------------------------------- #
# Writing a preview
# --------------------------------------------------------------------------- #


def _audio_seconds(audio: Path, fallback: float) -> float:
    try:
        with wave.open(str(audio), "rb") as wf:
            return wf.getnframes() / float(wf.getframerate() or 1)
    except (wave.Error, OSError, EOFError):
        return fallback


def write_preview(result: AlignmentResult, audio: Path, out_dir: Path, name: str, *,
                  window: Window | None = None, words: bool = False, tick: str = "auto",
                  runner: Runner = _default_runner) -> list[Path]:
    """Every file for one alignment. Returns the paths written."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tracks = build_tracks(result, window)
    if window is None:
        start, duration = 0.0, _audio_seconds(audio, result.track_duration)
    else:
        start, duration = window[0], window[1] - window[0]
    written: list[Path] = []

    def write_pair(stem: str, cues: Sequence[Cue | FlatCue]) -> Path:
        srt = out_dir / f"{stem}.srt"
        srt.write_text(render_srt(cues), encoding="utf-8")
        vtt = out_dir / f"{stem}.vtt"
        vtt.write_text(render_vtt(cues), encoding="utf-8")
        written.extend([srt, vtt])
        return srt

    combined = sorted((c for t in tracks for c in t.cues), key=lambda c: (c.start, c.end))
    write_pair(name, combined)
    for track in tracks:
        write_pair(f"{name}.{track.key}", track.cues)
    word_cues = build_word_cues(tracks) if words else []
    if words:
        write_pair(f"{name}.words", sorted(word_cues, key=lambda c: (c.start, c.end)))

    streams: list[tuple[list[Cue], str]] = [([c for t in tracks for c in t.cues], "All voices")]
    streams += [(list(t.cues), t.title) for t in tracks]
    if words:
        streams.append((word_cues, "Words"))
    with tempfile.TemporaryDirectory(prefix="mvm_preview_") as tmp:
        subtitles = []
        for number, (cues, title) in enumerate(streams):
            path = Path(tmp) / f"track{number}.srt"
            path.write_text(stream_srt(cues), encoding="utf-8")
            subtitles.append((path, title))
        mp4 = out_dir / f"{name}.mp4"
        _run(runner, mp4_argv(audio, subtitles, mp4, start=start, duration=duration))
        written.append(mp4)

        strand = tick
        if strand == "auto":
            strand = "counterpoint" if len(tracks) > 1 else "spine"
        if strand != "none":
            clicks = write_click_track(Path(tmp) / "clicks.wav", tick_onsets(tracks, strand),
                                       duration)
            wav = out_dir / f"{name}.tick.wav"
            _run(runner, tick_argv(audio, clicks, wav, start=start, duration=duration))
            written.append(wav)
    return written


def _parse_window(text: str) -> Window:
    from music_video_maker.stereo_placement import (  # noqa: PLC0415 -- only for --window
        StereoPlacementError,
        parse_window,
    )

    try:
        span = parse_window(text)
    except StereoPlacementError as exc:
        raise PreviewError(f"--window: {exc}") from exc
    return span.start, span.end


def main(argv: Sequence[str] | None = None, *, runner: Runner = _default_runner,
         model: object | None = None) -> int:
    """``python -m music_video_maker.alignment_preview``: 0 written, 1 failed, 2 bad usage."""
    parser = argparse.ArgumentParser(
        prog="python -m music_video_maker.alignment_preview",
        description="Subtitles, a soft-subtitled MP4 and a tick WAV to check an alignment "
                    "by eye and ear (#129).")
    source = parser.add_argument_group("where the alignment comes from (one of)")
    source.add_argument("--alignment", type=Path, help="a saved alignment JSON")
    source.add_argument("--lyrics", type=Path, help="align this lyrics file here")
    parser.add_argument("--audio", type=Path, required=True,
                        help="the audio to play (the master)")
    parser.add_argument("--align-audio", type=Path, default=None,
                        help="the audio to align against (default --audio; a run with a "
                             "vocal stem aligns against the stem)")
    parser.add_argument("--singers", default=None,
                        help="comma-separated names the lyrics' tags use (with --lyrics)")
    parser.add_argument("--lead", default=None,
                        help="the default lead vocalist (default: the first of --singers)")
    parser.add_argument("--model-size", default=alignment.DEFAULT_MODEL_SIZE,
                        help="stable-ts model size: use the run's alignment_model_size")
    parser.add_argument("--language", default=alignment.DEFAULT_LANGUAGE)
    parser.add_argument("--refine-spine-onsets", action="store_true",
                        help="as refine_spine_onsets = true in a run config (#129)")
    parser.add_argument("--placement", choices=("proportional", "anchored", "call-and-response",
                                         "both"),
                        default=None,
                        help="counterpoint placement (with --lyrics; default: as written). "
                             "'call-and-response' answers the spine's held last words (anchors, "
                             "where the file has them, still win). 'both' aligns once and "
                             "writes NAME-proportional.* and NAME-anchored.*")
    parser.add_argument("--window", default=None, help="START-END, e.g. 2:08-2:45")
    parser.add_argument("--words", action="store_true", help="also write karaoke word cues")
    parser.add_argument("--tick", choices=TICK_CHOICES, default="auto",
                        help="which strand's line starts get a click (default: the "
                             "counterpoint when there is one, else the spine)")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--name", default="preview", help="file name stem")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s | %(message)s")

    def usage(message: str) -> int:
        sys.stderr.write(f"alignment_preview: {message}\n")
        return 2

    if (args.alignment is None) == (args.lyrics is None):
        return usage("give exactly one of --alignment and --lyrics")
    try:
        window = _parse_window(args.window) if args.window else None
    except PreviewError as exc:
        return usage(str(exc))
    try:
        if args.alignment is not None:
            if args.placement is not None:
                return usage("--placement needs --lyrics: a saved alignment is already placed")
            results = {"": load_alignment(args.alignment)}
        else:
            if not args.singers:
                return usage("--lyrics needs --singers (the names its tags use)")
            singers = [s.strip() for s in args.singers.split(",") if s.strip()]
            placements = {None: ("as-written",), "both": ("proportional", "anchored")}.get(
                args.placement, (args.placement,))
            placed = align_placements(args.lyrics, args.align_audio or args.audio, singers,
                                      args.lead or singers[0], placements=placements,
                                      model=model, model_size=args.model_size,
                                      language=args.language,
                                      refine_spine_onsets=args.refine_spine_onsets)
            results = {(f"-{k}" if args.placement == "both" else ""): v for k, v in placed.items()}
        for suffix, result in results.items():
            name = f"{args.name}{suffix}"
            if args.lyrics is not None:
                save_alignment(result, args.out / f"{name}.alignment.json")
            for path in write_preview(result, args.audio, args.out, name, window=window,
                                      words=args.words, tick=args.tick, runner=runner):
                logger.info("wrote %s", path)
    except PreviewError as exc:
        sys.stderr.write(f"alignment_preview: {exc}\n")
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
