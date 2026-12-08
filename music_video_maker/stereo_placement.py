"""Where does each singer sit in the stereo field? And, if apart, split them (#128).

**General form:** in a song with two or more singers, measure where each one
sits in the stereo field *before* reaching for a separation model. Every
separation model tried on #128's duet was fed a mono downmix and so threw that
cue away; a time-frequency split by stereo position needs no model and, for
the report, no dependency beyond the standard library.

Two commands::

    python -m music_video_maker.stereo_placement report \\
        --stereo stems/htdemucs/master/vocals.wav --alignment alignment.json

    python -m music_video_maker.stereo_placement split \\
        --stereo stems/htdemucs/master/vocals.wav --alignment alignment.json \\
        --out-dir sep/ --window 2:08-2:45

``report`` takes each singer's **solo** segments from an ``AlignmentResult``
dumped as JSON (a segment whose ``characters`` names exactly one singer; a
segment two people share is measured separately as "shared"), and/or explicit
``--span NAME=START-END`` spans, and prints per singer the L/R balance in dB
(positive = louder left), the L/R correlation, which side the singer sits on
and how consistently, plus a verdict: is a pan split worth trying?

``split`` re-measures, refuses unless the verdict is SEPARATED, and writes one
mono stem per singer: that singer's own channel with a time-frequency mask
keeping only the bins panned toward its side,
``pan = |R| / (|L| + |R|)`` (0 hard left, 0.5 centre, 1 hard right). A bin is
kept fully once it sits ``threshold + edge`` toward the side and dropped below
``threshold``, with a linear ramp between. The STFT needs numpy: it is
imported lazily, from the existing ``[stereo]`` extra, and its absence is a
refusal naming the extra, never a traceback. The report never needs it.

Calibration, n=1 -- read before trusting the verdict
----------------------------------------------------
The thresholds below were set on ONE song (#128's duet, 2026-12-08), where
singer A's solo lines sat ~10 dB louder left and singer B's ~7 dB louder
right, every solo line on its singer's side, and a split at ``threshold``
0.70 took a section's two-voice share from 0.45 to 0.02 (listener: "mostly
her, some faint bleed"). The floors sit well inside that one song's margins
so that a song placed like it passes and a centred duet does not; where the
line between them truly falls is unmeasured. ``docs/duet-separation.md``
records the evidence and how the split was checked.

This module reads WAV with its own RIFF parser (PCM 8/16/24/32-bit and IEEE
float, plain or WAVE_FORMAT_EXTENSIBLE) because the stdlib ``wave`` module
refuses float and, before 3.12, extensible files -- and Demucs can write
either. It runs no subprocess and calls no model.
"""

from __future__ import annotations

import argparse
import json
import math
import operator
import re
import struct
import sys
from array import array
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from music_video_maker.contracts import AlignedSegment, AlignmentResult, WordTiming

# --------------------------------------------------------------------------- #
# Thresholds (n=1: one song, see the module docstring)
# --------------------------------------------------------------------------- #

SIDE_DB_MIN = 3.0
"""A singer whose solo lines are less than this many dB louder on one side is
"centre". Measured singers sat at ~10 and ~7 dB; 3 dB is under half the
weaker one. n=1."""

SPAN_AGREE_DB = 1.0
"""One solo span counts as being on its singer's side if its own balance
leans that way by at least this much. n=1."""

CONSISTENCY_MIN = 0.8
"""Share of a singer's (non-silent) solo time that must sit on its side. The
measured song: every solo span did. A singer who wanders would be cut in half
by a mask by position, whatever the aggregate says. n=1."""

SILENCE_DBFS = -60.0
"""Spans whose louder channel is below this are not measured (a segment the
aligner placed over a breath or a gap tells nothing about placement)."""

DEFAULT_THRESHOLD = 0.70
"""The split threshold that gave the 0.02 two-voice share in #128."""

DEFAULT_EDGE = 0.05
"""Soft-edge width above the threshold, as in #128's experiment."""

N_FFT = 2048
HOP = 512
_BLOCK_FRAMES = 1024

INSTALL_HINT = 'pip install -e ".[stereo]"'


class StereoPlacementError(RuntimeError):
    """A refusal with an operator-readable message (the CLI prints it, no traceback)."""


# --------------------------------------------------------------------------- #
# WAV reading
# --------------------------------------------------------------------------- #

_PCM = 1
_FLOAT = 3
_EXTENSIBLE = 0xFFFE


@dataclass(frozen=True)
class WavAudio:
    """Decoded interleaved samples, in raw units; ``scale`` is full scale."""

    path: Path
    sample_rate: int
    channels: int
    samples: array
    scale: float

    @property
    def frames(self) -> int:
        return len(self.samples) // self.channels

    @property
    def duration(self) -> float:
        return self.frames / self.sample_rate

    def channel(self, index: int, start_frame: int, end_frame: int) -> array:
        """One channel's samples for ``[start_frame, end_frame)``, raw units."""
        c = self.channels
        return self.samples[start_frame * c + index : end_frame * c : c]

    def frame_at(self, seconds: float) -> int:
        return max(0, min(self.frames, int(round(seconds * self.sample_rate))))


def _int_typecode(size: int) -> str:
    for code in ("i", "l"):
        if array(code).itemsize == size:
            return code
    raise StereoPlacementError(f"this platform has no {size}-byte integer array type")


def _decode(raw: bytes, tag: int, width: int) -> tuple[array, float]:
    if tag == _FLOAT and width in (4, 8):
        samples = array("f" if width == 4 else "d")
        samples.frombytes(raw[: len(raw) - len(raw) % width])
        scale = 1.0
    elif tag == _PCM and width == 1:
        samples = array("h", (b - 128 for b in raw))
        return samples, 128.0
    elif tag == _PCM and width == 2:
        samples = array("h")
        samples.frombytes(raw[: len(raw) - len(raw) % 2])
        scale = 32768.0
    elif tag == _PCM and width == 3:
        n = len(raw) // 3
        widened = bytearray(n * 4)  # little-endian: low byte 0, sign rides in the top byte
        widened[1::4] = raw[0 : n * 3 : 3]
        widened[2::4] = raw[1 : n * 3 : 3]
        widened[3::4] = raw[2 : n * 3 : 3]
        samples = array(_int_typecode(4))
        samples.frombytes(bytes(widened))
        scale = 2.0**31
    elif tag == _PCM and width == 4:
        samples = array(_int_typecode(4))
        samples.frombytes(raw[: len(raw) - len(raw) % 4])
        scale = 2.0**31
    else:
        raise StereoPlacementError(
            f"unsupported WAV encoding (format tag {tag:#x}, {width * 8}-bit); "
            "convert to PCM or float WAV first"
        )
    if sys.byteorder == "big":
        samples.byteswap()
    return samples, scale


def read_wav(path: Path | str) -> WavAudio:
    """Read a RIFF/WAVE file: PCM 8/16/24/32-bit or IEEE float, plain or extensible."""
    path = Path(path)
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise StereoPlacementError(f"could not read {path}: {exc}") from exc
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise StereoPlacementError(f"{path} is not a RIFF/WAVE file")
    pos = 12
    fmt: tuple[int, int, int, int] | None = None
    payload: bytes | None = None
    while pos + 8 <= len(data):
        cid = data[pos : pos + 4]
        size = struct.unpack_from("<I", data, pos + 4)[0]
        body = data[pos + 8 : pos + 8 + size]
        if cid == b"fmt " and len(body) >= 16:
            tag, channels, rate, _byte_rate, _align, bits = struct.unpack_from("<HHIIHH", body)
            if tag == _EXTENSIBLE and len(body) >= 26:
                tag = struct.unpack_from("<H", body, 24)[0]
            fmt = (tag, channels, rate, bits)
        elif cid == b"data":
            payload = body
            break
        pos += 8 + size + (size & 1)
    if fmt is None or payload is None:
        raise StereoPlacementError(f"{path} has no fmt or data chunk")
    tag, channels, rate, bits = fmt
    if channels < 1 or rate < 1:
        raise StereoPlacementError(f"{path} declares {channels} channels at {rate} Hz")
    samples, scale = _decode(payload, tag, (bits + 7) // 8)
    samples = samples[: len(samples) - len(samples) % channels]
    return WavAudio(path=path, sample_rate=rate, channels=channels, samples=samples, scale=scale)


# --------------------------------------------------------------------------- #
# Measuring
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Span:
    start: float
    end: float


def _dbfs(power: float) -> float:
    return 10 * math.log10(power) if power > 0 else -math.inf


@dataclass(frozen=True)
class Measure:
    """Placement over one span, or several pooled as if concatenated."""

    seconds: float
    left_dbfs: float
    right_dbfs: float
    correlation: float | None
    silent: bool

    @property
    def balance_db(self) -> float:
        """Left minus right, dB: positive = louder left."""
        if self.silent or math.isinf(self.left_dbfs) or math.isinf(self.right_dbfs):
            return 0.0
        return self.left_dbfs - self.right_dbfs

    def to_dict(self) -> dict:
        return {
            "seconds": round(self.seconds, 3),
            "left_dbfs": None if math.isinf(self.left_dbfs) else round(self.left_dbfs, 2),
            "right_dbfs": None if math.isinf(self.right_dbfs) else round(self.right_dbfs, 2),
            "balance_db": round(self.balance_db, 2),
            "correlation": None if self.correlation is None else round(self.correlation, 3),
            "silent": self.silent,
        }


@dataclass
class _Sums:
    n: int = 0
    sl: float = 0.0
    sr: float = 0.0
    sll: float = 0.0
    srr: float = 0.0
    slr: float = 0.0

    def add(self, left: array, right: array) -> None:
        self.n += len(left)
        self.sl += sum(left)
        self.sr += sum(right)
        self.sll += sum(map(operator.mul, left, left))
        self.srr += sum(map(operator.mul, right, right))
        self.slr += sum(map(operator.mul, left, right))


def measure(audio: WavAudio, spans: Sequence[Span]) -> Measure:
    """Balance and correlation over ``spans`` pooled (clamped to the file)."""
    if audio.channels != 2:
        raise StereoPlacementError(
            f"{audio.path} has {audio.channels} channel(s); placement needs 2 channels"
        )
    sums = _Sums()
    for span in spans:
        a, b = audio.frame_at(span.start), audio.frame_at(span.end)
        if b > a:
            sums.add(audio.channel(0, a, b), audio.channel(1, a, b))
    seconds = sums.n / audio.sample_rate
    if sums.n == 0:
        return Measure(0.0, -math.inf, -math.inf, None, True)
    full = audio.scale * audio.scale
    left_db = _dbfs(sums.sll / sums.n / full)
    right_db = _dbfs(sums.srr / sums.n / full)
    silent = max(left_db, right_db) < SILENCE_DBFS
    var_l = sums.sll - sums.sl * sums.sl / sums.n
    var_r = sums.srr - sums.sr * sums.sr / sums.n
    cov = sums.slr - sums.sl * sums.sr / sums.n
    corr = None if silent or var_l <= 0 or var_r <= 0 else cov / math.sqrt(var_l * var_r)
    return Measure(seconds, left_db, right_db, corr, silent)


# --------------------------------------------------------------------------- #
# Spans from an alignment
# --------------------------------------------------------------------------- #


def solo_spans(alignment: AlignmentResult) -> dict[str, list[Span]]:
    """Each singer's solo segments: those whose ``characters`` name exactly one."""
    spans: dict[str, list[Span]] = {}
    for seg in alignment.segments:
        if len(seg.characters) == 1 and seg.end > seg.start:
            spans.setdefault(seg.characters[0], []).append(Span(seg.start, seg.end))
    return spans


def shared_spans(alignment: AlignmentResult) -> list[Span]:
    """Segments two or more singers share (measured as one pooled 'shared' row)."""
    return [
        Span(s.start, s.end)
        for s in alignment.segments
        if len(s.characters) >= 2 and s.end > s.start
    ]


def load_alignment_json(path: Path | str) -> AlignmentResult:
    """Read an ``AlignmentResult`` dumped as JSON (``{"segments": [...]}`` or a list)."""
    path = Path(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise StereoPlacementError(f"could not read an alignment from {path}: {exc}") from exc
    rows = payload.get("segments") if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise StereoPlacementError(f"{path} does not hold a list of segments")
    segments: list[AlignedSegment] = []
    for position, row in enumerate(rows):
        try:
            words = tuple(
                WordTiming(str(w["word"]), float(w["start"]), float(w["end"]))
                for w in row.get("words", ())
            )
            segments.append(
                AlignedSegment(
                    index=int(row.get("index", position)),
                    text=str(row.get("text", "")),
                    start=float(row["start"]),
                    end=float(row["end"]),
                    words=words,
                    characters=tuple(str(c) for c in row.get("characters", ())),
                    characters_authored=bool(row.get("characters_authored", False)),
                )
            )
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise StereoPlacementError(f"{path} segment {position} is malformed: {exc}") from exc
    duration = payload.get("track_duration") if isinstance(payload, dict) else None
    if duration is None:
        duration = max((s.end for s in segments), default=0.0)
    return AlignmentResult(segments=tuple(segments), track_duration=float(duration))


def _parse_time(text: str) -> float:
    text = text.strip()
    if ":" in text:
        minutes, seconds = text.split(":", 1)
        return int(minutes) * 60 + float(seconds)
    return float(text)


def parse_window(text: str) -> Span:
    """``START-END`` in seconds or ``M:SS``, e.g. ``2:08-2:45`` or ``128-165``."""
    try:
        start_text, end_text = text.split("-")
        span = Span(_parse_time(start_text), _parse_time(end_text))
    except ValueError as exc:
        raise StereoPlacementError(f"not a START-END window: {text!r}") from exc
    if not span.end > span.start >= 0:
        raise StereoPlacementError(f"window must run forwards from 0 or later: {text!r}")
    return span


def parse_singer_span(text: str) -> tuple[str, Span]:
    """``NAME=START-END``."""
    name, sep, window = text.rpartition("=")
    if not sep or not name.strip():
        raise StereoPlacementError(f"not a NAME=START-END span: {text!r}")
    return name.strip(), parse_window(window)


# --------------------------------------------------------------------------- #
# The report
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class SingerPlacement:
    singer: str
    pooled: Measure
    spans: tuple[tuple[Span, Measure], ...]
    side: str | None
    """``"left"``, ``"right"``, ``"centre"``, or None when silent over its spans."""
    consistency: float
    """Share of the singer's non-silent solo time whose own balance leans the
    pooled way by at least :data:`SPAN_AGREE_DB`."""

    @property
    def balance_db(self) -> float:
        return self.pooled.balance_db

    @property
    def correlation(self) -> float | None:
        return self.pooled.correlation

    def to_dict(self) -> dict:
        return {
            "singer": self.singer,
            "side": self.side,
            "consistency": round(self.consistency, 3),
            **self.pooled.to_dict(),
            "spans": [{"start": s.start, "end": s.end, **m.to_dict()} for s, m in self.spans],
        }


@dataclass(frozen=True)
class PlacementReport:
    source: Path
    sample_rate: int
    channels: int
    duration: float
    singers: tuple[SingerPlacement, ...]
    shared: Measure | None
    sections: tuple[tuple[Span, Measure], ...]
    separated: bool
    reasons: tuple[str, ...]
    thresholds: dict = field(default_factory=dict)
    within: Span | None = None
    """When set, only spans inside this window (clipped to it) were measured."""

    def singer(self, name: str) -> SingerPlacement:
        for placement in self.singers:
            if placement.singer == name:
                return placement
        raise KeyError(name)

    def side_of(self, name: str) -> str | None:
        return self.singer(name).side

    def to_dict(self) -> dict:
        return {
            "source": str(self.source),
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "duration": round(self.duration, 3),
            "separated": self.separated,
            "reasons": list(self.reasons),
            "within": None
            if self.within is None
            else {"start": self.within.start, "end": self.within.end},
            "thresholds": self.thresholds,
            "singers": [s.to_dict() for s in self.singers],
            "shared": None if self.shared is None else self.shared.to_dict(),
            "sections": [{"start": s.start, "end": s.end, **m.to_dict()} for s, m in self.sections],
        }


def _thresholds() -> dict:
    return {
        "side_db_min": SIDE_DB_MIN,
        "span_agree_db": SPAN_AGREE_DB,
        "consistency_min": CONSISTENCY_MIN,
        "silence_dbfs": SILENCE_DBFS,
        "calibration": "n=1 (one duet, #128); see docs/duet-separation.md",
    }


def _place(audio: WavAudio, singer: str, spans: Sequence[Span]) -> SingerPlacement:
    pooled = measure(audio, spans)
    per_span = tuple((s, measure(audio, [s])) for s in spans)
    if pooled.silent:
        return SingerPlacement(singer, pooled, per_span, None, 0.0)
    balance = pooled.balance_db
    side = "centre" if abs(balance) < SIDE_DB_MIN else ("left" if balance > 0 else "right")
    sign = 1.0 if balance >= 0 else -1.0
    voiced = [(s, m) for s, m in per_span if not m.silent]
    total = sum(m.seconds for _, m in voiced)
    agree = sum(m.seconds for _, m in voiced if sign * m.balance_db >= SPAN_AGREE_DB)
    return SingerPlacement(singer, pooled, per_span, side, agree / total if total else 0.0)


def _clip(spans: Sequence[Span], within: Span | None) -> list[Span]:
    if within is None:
        return list(spans)
    out = []
    for s in spans:
        start, end = max(s.start, within.start), min(s.end, within.end)
        if end > start:
            out.append(Span(start, end))
    return out


def placement_report(
    stereo: Path | str | WavAudio,
    singer_spans: Mapping[str, Sequence[Span]],
    *,
    shared: Sequence[Span] = (),
    sections: Sequence[Span] = (),
    within: Span | None = None,
) -> PlacementReport:
    """Measure each singer's spans and decide whether a pan split is worth trying.

    ``within`` restricts every singer's spans and the shared spans to one
    window (clipped), for a song whose placement changes between sections:
    measure near the part you mean to split. ``sections`` are never clipped."""
    audio = stereo if isinstance(stereo, WavAudio) else read_wav(stereo)
    reasons: list[str] = []
    if audio.channels != 2:
        reasons.append(f"not stereo: {audio.channels} channel(s); nothing to split by position")
        return PlacementReport(
            audio.path,
            audio.sample_rate,
            audio.channels,
            audio.duration,
            (),
            None,
            (),
            False,
            tuple(reasons),
            _thresholds(),
            within,
        )
    singer_spans = {name: _clip(spans, within) for name, spans in singer_spans.items()}
    singer_spans = {name: spans for name, spans in singer_spans.items() if spans}
    shared = _clip(shared, within)
    singers = tuple(_place(audio, name, spans) for name, spans in singer_spans.items())
    shared_measure = measure(audio, shared) if shared else None
    section_measures = tuple((s, measure(audio, [s])) for s in sections)

    if len(singers) < 2:
        reasons.append("needs two singers with solo spans; a pan split has nothing to separate")
    elif len(singers) > 2:
        reasons.append("more than two singers: a split into two sides cannot give one per singer")
    for p in singers:
        if p.side is None:
            reasons.append(f"{p.singer}: silent over its solo spans (below {SILENCE_DBFS:g} dBFS)")
            continue
        if p.side == "centre":
            reasons.append(
                f"{p.singer}: sits in the centre ({p.balance_db:+.1f} dB, "
                f"under the {SIDE_DB_MIN:g} dB floor)"
            )
        if p.consistency < CONSISTENCY_MIN:
            reasons.append(
                f"{p.singer}: not consistent -- {p.consistency:.0%} of its solo time "
                f"leans its way (needs {CONSISTENCY_MIN:.0%})"
            )
    sides = [p.side for p in singers if p.side in ("left", "right")]
    if len(sides) == 2 and sides[0] == sides[1]:
        reasons.append(f"both singers sit on the same side ({sides[0]})")
    separated = not reasons and sorted(sides) == ["left", "right"]
    return PlacementReport(
        audio.path,
        audio.sample_rate,
        audio.channels,
        audio.duration,
        singers,
        shared_measure,
        section_measures,
        separated,
        tuple(reasons),
        _thresholds(),
        within,
    )


def report_from_alignment(
    stereo: Path | str | WavAudio,
    alignment: AlignmentResult,
    *,
    extra_spans: Mapping[str, Sequence[Span]] | None = None,
    sections: Sequence[Span] = (),
    within: Span | None = None,
) -> PlacementReport:
    """The report over an alignment's solo segments (plus any explicit spans)."""
    spans = solo_spans(alignment)
    for name, more in (extra_spans or {}).items():
        spans.setdefault(name, []).extend(more)
    return placement_report(
        stereo, spans, shared=shared_spans(alignment), sections=sections, within=within
    )


def _fmt_corr(value: float | None) -> str:
    return "   -" if value is None else f"{value:5.2f}"


def format_report(report: PlacementReport) -> str:
    lines = [f"stereo placement (#128) of {report.source}"]
    if report.within is not None:
        lines[0] += f", spans within [{report.within.start:g}-{report.within.end:g}]"
    try:
        stat = report.source.stat()
        lines.append(
            f"  {stat.st_size} bytes, mtime {stat.st_mtime:.0f}; "
            f"{report.channels} ch, {report.sample_rate} Hz, {report.duration:.1f} s"
        )
    except OSError:
        lines.append("  (file no longer readable)")
    if report.channels == 2:
        lines.append(f"  {'singer':<16}{'solo s':>8}{'L-R dB':>8}{'corr':>7}  side    consistent")
        for p in report.singers:
            side = p.side or "silent"
            lines.append(
                f"  {p.singer:<16}{p.pooled.seconds:8.1f}{p.balance_db:+8.1f}"
                f"{_fmt_corr(p.correlation):>7}  {side:<7} {p.consistency:5.0%}"
            )
        if report.shared is not None:
            m = report.shared
            lines.append(
                f"  {'(shared lines)':<16}{m.seconds:8.1f}{m.balance_db:+8.1f}"
                f"{_fmt_corr(m.correlation):>7}"
            )
        for span, m in report.sections:
            label = f"[{span.start:g}-{span.end:g}]"
            lines.append(
                f"  {label:<16}{m.seconds:8.1f}{m.balance_db:+8.1f}{_fmt_corr(m.correlation):>7}"
            )
        off = []
        for p in report.singers:
            if p.side is None:
                continue
            sign = 1.0 if p.balance_db >= 0 else -1.0
            for span, m in p.spans:
                if not m.silent and sign * m.balance_db < SPAN_AGREE_DB:
                    off.append(
                        f"    {p.singer:<14}[{span.start:g}-{span.end:g}]  {m.balance_db:+.1f} dB"
                        f"  corr {_fmt_corr(m.correlation).strip()}"
                    )
        if off:
            lines.append(
                "  spans off their singer's side (a wrong tag, a second voice, or a"
                " placement change -- listen):"
            )
            lines.extend(off)
    verdict = "SEPARATED: a pan split is worth trying" if report.separated else "NOT SEPARATED"
    lines.append(f"verdict: {verdict}")
    lines.extend(f"  - {r}" for r in report.reasons)
    lines.append(
        f"thresholds: side >= {SIDE_DB_MIN:g} dB, span agrees at >= {SPAN_AGREE_DB:g} dB, "
        f"consistency >= {CONSISTENCY_MIN:.0%}; calibrated n=1 (one duet), not a law"
    )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# The pan split
# --------------------------------------------------------------------------- #


def _numpy():
    try:
        import numpy
    except ImportError as exc:
        raise StereoPlacementError(
            f"the pan split needs numpy for its STFT; install the extra: {INSTALL_HINT} "
            "(the placement report itself needs nothing)"
        ) from exc
    return numpy


def stem_filename(singer: str, side: str) -> str:
    return f"{re.sub(r'[^A-Za-z0-9._-]', '_', singer)}.{side}.wav"


def _split_channels(np, left, right, threshold: float, edge: float):
    """Return (left_out, right_out): each channel masked to bins panned its way."""
    n = len(left)
    pad = N_FFT // 2
    xl = np.pad(left, (pad, pad + N_FFT))
    xr = np.pad(right, (pad, pad + N_FFT))
    window = np.hanning(N_FFT + 1)[:-1]
    n_frames = (n + 2 * pad - N_FFT) // HOP + 2
    view_l = np.lib.stride_tricks.sliding_window_view(xl, N_FFT)[::HOP][:n_frames]
    view_r = np.lib.stride_tricks.sliding_window_view(xr, N_FFT)[::HOP][:n_frames]
    out_l = np.zeros(len(xl))
    out_r = np.zeros(len(xr))
    norm = np.zeros(len(xl))
    for b0 in range(0, n_frames, _BLOCK_FRAMES):
        sl = np.fft.rfft(view_l[b0 : b0 + _BLOCK_FRAMES] * window, axis=1)
        sr = np.fft.rfft(view_r[b0 : b0 + _BLOCK_FRAMES] * window, axis=1)
        pan = np.abs(sr) / (np.abs(sl) + np.abs(sr) + 1e-12)
        keep_r = np.clip((pan - threshold) / edge, 0.0, 1.0)
        keep_l = np.clip(((1.0 - pan) - threshold) / edge, 0.0, 1.0)
        yl = np.fft.irfft(sl * keep_l, n=N_FFT, axis=1) * window
        yr = np.fft.irfft(sr * keep_r, n=N_FFT, axis=1) * window
        for k in range(yl.shape[0]):
            at = (b0 + k) * HOP
            out_l[at : at + N_FFT] += yl[k]
            out_r[at : at + N_FFT] += yr[k]
            norm[at : at + N_FFT] += window * window
    norm = np.where(norm > 1e-8, norm, 1.0)
    return (out_l / norm)[pad : pad + n], (out_r / norm)[pad : pad + n]


def _write_mono16(np, path: Path, samples, rate: int) -> None:
    import wave

    clipped = np.clip(samples, -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(pcm.tobytes())


def pan_split(
    stereo: Path | str,
    report: PlacementReport,
    out_dir: Path | str,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    edge: float = DEFAULT_EDGE,
    window: Span | None = None,
) -> dict[str, Path]:
    """Write one mono stem per singer, masked to its side; refuses unless separated.

    The side each singer gets is the report's, never a guess: ``report`` must
    have been measured on this same file and say SEPARATED."""
    if not 0.5 < threshold < 1.0:
        raise StereoPlacementError(f"threshold must be in (0.5, 1.0), got {threshold}")
    if not 0.0 < edge <= 1.0 - threshold:
        raise StereoPlacementError(f"edge must be in (0, {1.0 - threshold:.2f}], got {edge}")
    stereo = Path(stereo)
    if stereo.resolve() != report.source.resolve():
        raise StereoPlacementError(f"the report was measured on {report.source}, not {stereo}")
    if not report.separated:
        raise StereoPlacementError(
            "the placement report says the singers are not separated; a pan split is not offered: "
            + "; ".join(report.reasons)
        )
    np = _numpy()
    audio = read_wav(stereo)
    a, b = (
        (0, audio.frames)
        if window is None
        else (audio.frame_at(window.start), audio.frame_at(window.end))
    )
    if b <= a:
        raise StereoPlacementError(f"window {window} lies outside {stereo}")
    left = np.asarray(audio.channel(0, a, b), dtype=np.float64) / audio.scale
    right = np.asarray(audio.channel(1, a, b), dtype=np.float64) / audio.scale
    out_l, out_r = _split_channels(np, left, right, threshold, edge)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stems: dict[str, Path] = {}
    for p in report.singers:
        path = out_dir / stem_filename(p.singer, p.side or "centre")
        _write_mono16(np, path, out_l if p.side == "left" else out_r, audio.sample_rate)
        stems[p.singer] = path
    return stems


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m music_video_maker.stereo_placement",
        description="Measure where each singer sits in the stereo field and, if they are "
        "apart, split them by stereo position (#128).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--stereo", type=Path, required=True, help="stereo WAV, ideally the isolated vocal stem"
        )
        p.add_argument(
            "--alignment",
            type=Path,
            help="AlignmentResult JSON; each singer's solo segments are its spans",
        )
        p.add_argument(
            "--span",
            action="append",
            default=[],
            metavar="NAME=START-END",
            help="an explicit solo span (repeatable; adds to --alignment's)",
        )
        p.add_argument(
            "--within",
            metavar="START-END",
            help="measure only spans inside this window (placement can change "
            "between sections; measure near what you mean to split)",
        )

    report = sub.add_parser("report", help="print the placement report and verdict")
    common(report)
    report.add_argument(
        "--section",
        action="append",
        default=[],
        metavar="START-END",
        help="also measure this window (e.g. a two-voice section)",
    )
    report.add_argument("--json", type=Path, help="also write the report here as JSON")

    split = sub.add_parser("split", help="write one stem per singer, masked by stereo position")
    common(split)
    split.add_argument("--out-dir", type=Path, required=True)
    split.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"pan position toward a side to keep (default {DEFAULT_THRESHOLD})",
    )
    split.add_argument(
        "--edge",
        type=float,
        default=DEFAULT_EDGE,
        help=f"soft-edge width above the threshold (default {DEFAULT_EDGE})",
    )
    split.add_argument("--window", help="only split START-END (seconds or M:SS)")
    return parser


def _report_from_args(args: argparse.Namespace, sections: Sequence[Span]) -> PlacementReport:
    extra: dict[str, list[Span]] = {}
    for text in args.span:
        name, span = parse_singer_span(text)
        extra.setdefault(name, []).append(span)
    within = parse_window(args.within) if args.within else None
    if args.alignment is not None:
        alignment = load_alignment_json(args.alignment)
        return report_from_alignment(
            args.stereo, alignment, extra_spans=extra, sections=sections, within=within
        )
    return placement_report(args.stereo, extra, sections=sections, within=within)


def _emit(text: str, *, err: bool = False) -> None:
    # The report IS the product an operator reads in a terminal, as with
    # calibrate_voicing's table: a logger's timestamps would mangle the columns.
    print(text, file=sys.stderr if err else sys.stdout)  # noqa: T201


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.alignment is None and not args.span:
        _emit("error: give --alignment or --span (each singer's solo spans)", err=True)
        return 2
    try:
        if args.command == "report":
            sections = [parse_window(s) for s in args.section]
            report = _report_from_args(args, sections)
            _emit(format_report(report))
            if args.json is not None:
                args.json.write_text(
                    json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8"
                )
            return 0 if report.separated else 1
        window = parse_window(args.window) if args.window else None
        report = _report_from_args(args, ())
        _emit(format_report(report))
        if not report.separated:
            _emit("refused: the singers are not separated; a pan split is not offered", err=True)
            return 1
        stems = pan_split(
            args.stereo,
            report,
            args.out_dir,
            threshold=args.threshold,
            edge=args.edge,
            window=window,
        )
    except StereoPlacementError as exc:
        _emit(f"error: {exc}", err=True)
        return 2
    for singer, path in stems.items():
        _emit(f"wrote {singer} ({report.side_of(singer)}): {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
