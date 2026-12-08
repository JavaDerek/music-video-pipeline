"""Lay synthesized speech out so every chunk is nearly full of it (#110).

**General form: a negative result for one layout is not a negative result for laying speech
out.** When the voice is synthesized a sentence at a time, the timeline is a choice, not a
measurement. A sung master is fixed: the vocalist breathed where they breathed, and slicing
(#70) can only pick the least-bad place to cut a phrase. A text-to-speech master is assembled
from takes, so the layout can be chosen to suit the lip-sync model instead.

**What the first layout got wrong (#107, kept here as the reason this one exists).** It grouped
lines greedily, joined them with a fixed gap, and padded each chunk's tail with silence up to
the 124-frame floor. Every structural target was met (3 of 20 cuts mid-phrase, all within 0.8 %
of an edge; no chunk opening more than a second before its first word), and a viewer graded the
lip-sync **much worse** than ordinary slicing (B+). The likeliest mechanism is #103: the lyric
in the prompt drives the mouth on its own clock, so a mouth given 1.5-2 s of silence after its
line runs on into it. Padding was the defect, not laying speech out.

**What replaced it, and what it scored.** An 87 s monologue, one performer, frontal close-up,
1344x768, laid out by these rules and re-rolled with ``syncscore`` (#109): 11 of 13 chunks in
sync, and the viewer passed the whole clip as "perfect", against B+ for ordinary slicing.

The rules, each a named constant below with its evidence:

* a chunk is 124 or 141 frames (the lengths measured safe on a 24 GB card);
* **whole sentences** per chunk, 1-3 of them; a sentence no take of which fits is refused, and
  the caller splits it at a clause break (clause-by-clause *delivery* made sync worse);
* the chunk is **nearly full of speech**: at most :data:`MAX_TRAILING` of silence after the last
  word, because the mouth re-performs into a silent tail (#103);
* the first word starts :data:`LEAD` after the chunk does, because H3 moves the mouth from frame
  0 (#79); each take's own leading silence is trimmed first (XTTS adds 0.1-0.2 s);
* to fill a chunk: choose among the takes, then widen the pauses between sentences up to
  :data:`GAP_MAX`, then slow the whole chunk, pitch-preserving, down to :data:`MIN_TEMPO`
  (a synthesis engine's own speed control barely moves duration; take-to-take variance is
  +-20 %, which is why several takes are worth more than one);
* a sentence that fills nothing however it is read is laid out **underfilled** and named, so the
  caller can record more takes of just those lines and run the layout again.

The layout is a dynamic programme over consecutive groups x every take combination x both chunk
lengths, minimising the cost in :func:`_best_group` plus :data:`SECTION_COST` for a group that
crosses a section; the trailing limit is relaxed (:data:`TRAILING_LADDER`) only if nothing fits.

**Output: one ``[[segment]] frames = N`` per chunk** (#111), each with its own wav padded to
exactly ``N`` frames and its own text, plus ``layout.json`` recording every placement, tempo,
gap, trailing silence and ``cut_at`` -- where the edit should cut, :data:`CUT_BEFORE_END` before
the last word's recorded end, because a synthesized line's recorded end includes about 0.3 s
of decay and the re-mouthing lives in the tail. Recording takes is the caller's job: this
module synthesizes nothing.

Stdlib only (``wave`` + ``array``) except the pitch-preserving slow-down, which is ffmpeg's
``atempo`` through an injectable runner. 16-bit PCM mono in and out.
"""

from __future__ import annotations

import argparse
import array
import itertools
import json
import logging
import math
import subprocess
import sys
import tempfile
import wave
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

FPS = 24
CHUNK_FRAMES = (124, 141)
"""The chunk lengths measured safe on a 24 GB card; 124 is H3's trained floor."""
LEAD = 0.10
"""Seconds from chunk start to first word. H3 moves the mouth from frame 0 (#79); measured lead
0.10 s on the "perfect" monologue."""
GAP_MIN, GAP_DEFAULT, GAP_MAX = 0.20, 0.30, 0.45
"""Pause between two sentences in one chunk: never under 0.20, 0.30 is natural, widened to 0.45
before anything is slowed."""
MAX_TRAILING = 0.55
"""Most silence allowed after the last word. 4.1 s of speech in 5.17 s drifted on 2 seeds;
5.08/5.17 and 5.38/5.875 held (#103)."""
TARGET_TRAILING = 0.15
"""Trailing silence the slow-down aims for, so a chunk is not slowed to end on its last word."""
MAX_GROUP = 3
"""Most sentences in one chunk."""
MIN_TEMPO = 0.90
"""Slowest playback, pitch-preserving (``atempo``). Not measured further than this."""
TEMPO_COST, CHUNK_COST, SECTION_COST, FLAGGED_TAKE_COST = 3.0, 0.05, 0.30, 1.0
"""Cost weights: slowing is expensive, a chunk is nearly free, crossing a section and using a
take the caller flagged (e.g. by an ASR check) are discouraged."""
TRAILING_LADDER = (MAX_TRAILING, 1.0, 2.0, math.inf)
"""The trailing limit relaxes only if no layout fits; anything past MAX_TRAILING is underfilled."""
CUT_BEFORE_END = 0.20
"""The edit cuts this far before the chunk's recorded speech end (tuned by eye, -0.10..-0.30): a
synthesized line's recorded end includes ~0.3 s of decay, and #103's re-mouthing is in the tail."""
SILENCE_THRESHOLD = 0.02
"""Fraction of full scale below which a sample counts as silence when trimming a take."""

Runner = Callable[[Sequence[str]], "subprocess.CompletedProcess"]


class SpeechPlanError(ValueError):
    """The sentences cannot be laid out as asked (bad audio, or a sentence too long)."""


@dataclass(frozen=True)
class Take:
    audio: Path
    duration: float
    """Seconds of speech, after its leading and trailing silence are trimmed."""
    usable: bool = True
    """The caller's own verdict (an ASR check, an ear). A flagged take is used only if it pays."""


@dataclass(frozen=True)
class Sentence:
    text: str
    takes: tuple[Take, ...]
    section: str = ""


@dataclass(frozen=True)
class Placement:
    sentence: int
    take: int
    start: float
    """Seconds into the chunk."""
    tempo: float


@dataclass(frozen=True)
class LaidChunk:
    chunk_id: int
    frames: int
    placements: tuple[Placement, ...]
    gap: float
    trailing: float
    tempo: float
    underfilled: bool

    @property
    def seconds(self) -> float:
        return self.frames / FPS

    @property
    def speech_end(self) -> float:
        return self.seconds - self.trailing

    @property
    def cut_at(self) -> float:
        return self.speech_end - CUT_BEFORE_END


@dataclass(frozen=True)
class Layout:
    chunks: tuple[LaidChunk, ...]
    sentences: tuple[Sentence, ...]
    cost: float
    max_trailing: float
    """The rung of :data:`TRAILING_LADDER` the layout needed."""

    @property
    def wants_more_takes(self) -> tuple[int, ...]:
        """Sentences in underfilled chunks: record more takes of these and lay out again."""
        return tuple(p.sentence for c in self.chunks if c.underfilled for p in c.placements)


# --------------------------------------------------------------------------- the layout


def _fit(takes: Sequence[Take], frames: int, max_trailing: float
         ) -> tuple[float, float, float] | None:
    """``(gap, trailing, tempo)`` for these takes in a chunk of ``frames``, or ``None``.
    Fill order: widen the pauses (to GAP_MAX), then slow the chunk (to MIN_TEMPO)."""
    length = frames / FPS
    speech = sum(t.duration for t in takes)
    n_gaps = len(takes) - 1
    if LEAD + speech + n_gaps * GAP_MIN > length + 1e-9:
        return None
    full = length - LEAD - n_gaps * GAP_MAX - TARGET_TRAILING
    tempo = min(1.0, max(MIN_TEMPO, speech / full)) if full > 0 else 1.0
    room = length - LEAD - speech / tempo
    if room < n_gaps * GAP_MIN - 1e-9:
        tempo, room = 1.0, length - LEAD - speech
    gap = min(GAP_MAX, room / n_gaps) if n_gaps else 0.0
    trailing = room - n_gaps * gap
    if trailing < -1e-9 or trailing > max_trailing:
        return None
    return gap, max(0.0, trailing), tempo


def _best_group(group: Sequence[Sentence], max_trailing: float):
    best = None
    for choice in itertools.product(*(range(len(s.takes)) for s in group)):
        takes = [s.takes[i] for s, i in zip(group, choice, strict=True)]
        flagged = sum(not t.usable for t in takes)
        for frames in CHUNK_FRAMES:
            fit = _fit(takes, frames, max_trailing)
            if fit is None:
                continue
            gap, trailing, tempo = fit
            stretch = max(0.0, gap - GAP_DEFAULT) * (len(takes) - 1)
            cost = (trailing + 0.5 * stretch + TEMPO_COST * (1.0 - tempo) + CHUNK_COST
                    + FLAGGED_TAKE_COST * flagged)
            if best is None or cost < best[0]:
                best = (cost, frames, choice, gap, trailing, tempo)
    return best


def _solve(sentences: Sequence[Sentence], max_trailing: float):
    n = len(sentences)
    best: list = [None] * (n + 1)
    best[0] = (0.0, [])
    for i in range(1, n + 1):
        for size in range(1, min(MAX_GROUP, i) + 1):
            prev = best[i - size]
            if prev is None:
                continue
            group = sentences[i - size:i]
            choice = _best_group(group, max_trailing)
            if choice is None:
                continue
            crosses = len({s.section for s in group}) > 1
            cost = prev[0] + choice[0] + (SECTION_COST if crosses else 0.0)
            if best[i] is None or cost < best[i][0]:
                best[i] = (cost, [*prev[1], (i - size, choice)])
    return best[n]


def layout(sentences: Sequence[Sentence]) -> Layout:
    """Pack ``sentences`` into chunks by the rules in the module docstring."""
    sentences = tuple(sentences)
    if not sentences:
        raise SpeechPlanError("no sentences to lay out")
    longest = max(CHUNK_FRAMES) / FPS
    for index, s in enumerate(sentences):
        if not s.takes:
            raise SpeechPlanError(f"sentence {index} has no takes: {s.text!r}")
        if LEAD + min(t.duration for t in s.takes) > longest + 1e-9:
            raise SpeechPlanError(
                f"sentence {index} is longer than a {max(CHUNK_FRAMES)}-frame chunk in every "
                f"take (shortest {min(t.duration for t in s.takes):.2f}s): split it at a clause "
                f"break and synthesize the pieces: {s.text!r}"
            )
    for max_trailing in TRAILING_LADDER:
        solved = _solve(sentences, max_trailing)
        if solved is not None:
            break
    else:  # pragma: no cover -- the last rung is infinite and every sentence fits alone
        raise SpeechPlanError("no layout fits")
    total, groups = solved
    chunks = []
    for chunk_id, (first, (_, frames, choice, gap, trailing, tempo)) in enumerate(groups):
        t = LEAD
        placements = []
        for offset, take in enumerate(choice):
            index = first + offset
            placements.append(Placement(index, take, t, tempo))
            t += sentences[index].takes[take].duration / tempo + gap
        chunks.append(LaidChunk(chunk_id, frames, tuple(placements), gap, trailing, tempo,
                                underfilled=trailing > MAX_TRAILING + 1e-9))
    result = Layout(tuple(chunks), sentences, total, max_trailing)
    for index in result.wants_more_takes:
        logger.warning(
            "speechplan: sentence %d fills no chunk however it is read and is laid out "
            "underfilled; record more takes of it and lay out again: %r",
            index, sentences[index].text,
        )
    logger.info("speechplan: %d sentence(s) -> %d chunk(s), cost %.3f, trailing limit %s",
                len(sentences), len(chunks), total, max_trailing)
    return result


# --------------------------------------------------------------------------- audio


def _read_mono16(path: Path) -> tuple[array.array, int]:
    try:
        with wave.open(str(path), "rb") as handle:
            channels, width, rate = (handle.getnchannels(), handle.getsampwidth(),
                                     handle.getframerate())
            raw = handle.readframes(handle.getnframes())
    except (OSError, wave.Error) as exc:
        raise SpeechPlanError(f"cannot read {path} as WAV: {exc}") from exc
    if channels != 1 or width != 2:
        raise SpeechPlanError(
            f"{path} is {channels}-channel {8 * width}-bit; speechplan takes 16-bit mono PCM "
            "(convert with: ffmpeg -i in.wav -ac 1 -c:a pcm_s16le out.wav)"
        )
    samples = array.array("h")
    samples.frombytes(raw)
    if sys.byteorder == "big":
        samples.byteswap()
    return samples, rate


def _write_mono16(path: Path, samples: array.array, rate: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = samples
    if sys.byteorder == "big":
        data = array.array("h", samples)
        data.byteswap()
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(data.tobytes())
    return path


def trim_silence(samples: Sequence[int], threshold: float = SILENCE_THRESHOLD) -> tuple[int, int]:
    """``(first, last + 1)`` of the samples louder than ``threshold`` of full scale, or
    ``(0, 0)`` for a clip that is silence throughout."""
    level = int(threshold * 32767)
    first = next((i for i, s in enumerate(samples) if abs(s) > level), None)
    if first is None:
        return 0, 0
    last = next(i for i in range(len(samples) - 1, -1, -1) if abs(samples[i]) > level)
    return first, last + 1


def _trimmed(path: Path) -> tuple[array.array, int]:
    samples, rate = _read_mono16(path)
    first, end = trim_silence(samples)
    if end == 0:
        raise SpeechPlanError(f"{path} is silent")
    return samples[first:end], rate


def _default_runner(args: Sequence[str]) -> subprocess.CompletedProcess:
    return subprocess.run(list(args), capture_output=True, check=False)


def _stretch(samples: array.array, rate: int, tempo: float, runner: Runner) -> array.array:
    """Pitch-preserving slow-down through ffmpeg's ``atempo``."""
    with tempfile.TemporaryDirectory(prefix="mvm_speechplan_") as tmp:
        src = _write_mono16(Path(tmp) / "in.wav", samples, rate)
        dst = Path(tmp) / "out.wav"
        result = runner(["ffmpeg", "-y", "-v", "error", "-i", str(src),
                         "-filter:a", f"atempo={tempo:.6f}", "-ac", "1", "-ar", str(rate),
                         "-c:a", "pcm_s16le", str(dst)])
        if result.returncode != 0:
            raise SpeechPlanError(f"ffmpeg atempo failed: {result.stderr!r}"[-300:])
        out, _ = _read_mono16(dst)
    return out


def chunk_audio(layout_: Layout, chunk: LaidChunk, *, runner: Runner | None = None
                ) -> tuple[array.array, int]:
    """One chunk's audio: LEAD of silence, each take trimmed (and slowed if the chunk is),
    the pauses, then silence to exactly ``chunk.frames`` frames."""
    runner = runner or _default_runner
    out = array.array("h")
    rate = None
    for p in chunk.placements:
        samples, take_rate = _trimmed(layout_.sentences[p.sentence].takes[p.take].audio)
        if rate is None:
            rate = take_rate
            out.extend(array.array("h", bytes(2 * round(LEAD * rate))))
        elif take_rate != rate:
            raise SpeechPlanError("every take in a chunk must share one sample rate")
        if p.tempo < 0.999:   # within 1 ms over a chunk the trailing silence absorbs it
            samples = _stretch(samples, rate, p.tempo, runner)
        if len(out) < round(p.start * rate):
            out.extend(array.array("h", bytes(2 * (round(p.start * rate) - len(out)))))
        out.extend(samples)
    assert rate is not None
    total = round(chunk.frames * rate / FPS)
    if len(out) > total:
        out = out[:total]
    out.extend(array.array("h", bytes(2 * (total - len(out)))))
    return out, rate


def _toml(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def write_run(layout_: Layout, out_dir: Path, *, runner: Runner | None = None,
              position: str = "after") -> Path:
    """Write the run directory: ``segments/chunk_NN.wav`` (exactly N frames) and ``.txt``,
    ``segments.toml`` (one ``[[segment]] frames = N`` table each, to paste below a config's
    top-level keys), and ``layout.json``."""
    out_dir = Path(out_dir)
    tables = ["# Written by music_video_maker.speechplan (#110): one segment per chunk.",
              "# Paste BELOW every top-level key of the run config.", ""]
    report = []
    for chunk in layout_.chunks:
        name = f"chunk_{chunk.chunk_id:02d}"
        samples, rate = chunk_audio(layout_, chunk, runner=runner)
        _write_mono16(out_dir / "segments" / f"{name}.wav", samples, rate)
        text = " ".join(layout_.sentences[p.sentence].text.strip() for p in chunk.placements)
        (out_dir / "segments" / f"{name}.txt").write_text(text + "\n", encoding="utf-8")
        tables += ["[[segment]]", f"name = {_toml(name.replace('_', '-'))}",
                   f"position = {_toml(position)}", f"audio = {_toml(f'segments/{name}.wav')}",
                   f"script = {_toml(f'segments/{name}.txt')}", f"frames = {chunk.frames}", ""]
        report.append({
            "chunk_id": chunk.chunk_id, "segment": name.replace("_", "-"),
            "frames": chunk.frames, "tempo": chunk.tempo, "gap": chunk.gap,
            "trailing": chunk.trailing, "underfilled": chunk.underfilled,
            "speech_end": chunk.speech_end, "cut_at": chunk.cut_at,
            "placements": [
                {"sentence": p.sentence, "take": p.take, "start": p.start,
                 "audio": str(layout_.sentences[p.sentence].takes[p.take].audio),
                 "text": layout_.sentences[p.sentence].text}
                for p in chunk.placements
            ],
        })
    (out_dir / "segments.toml").write_text("\n".join(tables), encoding="utf-8")
    (out_dir / "layout.json").write_text(json.dumps({
        "fps": FPS, "cost": layout_.cost, "max_trailing": layout_.max_trailing,
        "wants_more_takes": [layout_.sentences[i].text for i in layout_.wants_more_takes],
        "chunks": report,
    }, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_dir


def load_sentences(path: Path) -> tuple[Sentence, ...]:
    """Read ``[{"text", "takes": [{"audio", "usable"?}], "section"?}, ...]``; the older
    ``{"text", "audio"}`` form is one take. Relative paths resolve against the file's own
    directory, and each take's duration is its speech with silence trimmed."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SpeechPlanError(f"cannot read sentences file {path}: {exc}") from exc
    if not isinstance(raw, list):
        raise SpeechPlanError(f"{path} must be a JSON list of sentences")
    base = Path(path).parent
    out = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            raise SpeechPlanError(f"{path} entry {index} needs a \"text\" string")
        specs = item.get("takes") or ([{"audio": item["audio"]}] if item.get("audio") else [])
        takes = []
        for spec in specs:
            audio = (base / spec["audio"]).resolve()
            samples, rate = _trimmed(audio)
            takes.append(Take(audio, len(samples) / rate, bool(spec.get("usable", True))))
        out.append(Sentence(item["text"], tuple(takes), str(item.get("section", ""))))
    return tuple(out)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m music_video_maker.speechplan",
        description="Pack synthesized sentence takes into chunks nearly full of speech (#110).",
    )
    parser.add_argument("sentences", type=Path,
                        help='JSON list of {"text", "takes": [{"audio", "usable"}], "section"}')
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--position", choices=("before", "after"), default="after")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s | %(message)s")
    try:
        laid = layout(load_sentences(args.sentences))
        write_run(laid, args.out_dir, runner=_default_runner, position=args.position)
    except SpeechPlanError as exc:
        logger.error("speechplan: %s", exc)
        return 1
    logger.info("speechplan: %d chunk(s) -> %s", len(laid.chunks), args.out_dir)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
