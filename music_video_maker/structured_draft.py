"""Draft a *structured* lyrics file from the operator's plain lyrics and a
transcript of the vocal stem (issue #129, part 2).

The operator hands over lyrics in whatever plain form they already have --
singer names as prose headings (``Name Surname: first line``, later just
``Name:``, ``Both:``), repeats not written out, perhaps a title or credit line
pasted in with them -- and :mod:`music_video_maker.draft_lyrics` already has a
transcript of the isolated vocal stem with per-word times (``*.words.json``).
This module combines the two into a draft in the normal lyrics format
(``docs/lyrics-format.md``), behind the same ``#!`` gate Stage 1 refuses, so the
operator's review is a read, not a re-derivation:

1. **Headings become tags.** Long and short forms of one name resolve to one
   cast name; ``Both`` / ``All`` / ``Everyone`` become ``[A & B]``. The words
   after a heading are kept verbatim -- typographic apostrophes included.
2. **Repeats are expanded in sung order.** The transcript's words are aligned
   against the operator's lines with an edit-distance alignment that may jump
   back to the start of any line (the jump is what a repeat is), so every
   repeat is emitted with the operator's own wording, and a repeat the plain
   lyrics did not write out carries a ``#! m:ss NEW -- repeat of ...`` note.
   Its singer tag is copied from the section the line was written in, and the
   note says so.
3. **Disagreements are flagged, never applied.** A word the transcript hears
   differently (or not at all, or with an extra word) in *every* hearing of a
   line, two or more hearings, gets a ``#!`` note naming both versions. One
   mishearing is not a disagreement: the measured ``medium`` transcript
   mishears about a quarter of its words.
4. **Each section opens with a ``#! m:ss`` marker** (where its first word was
   heard), so the operator can listen from there.

A line the transcript never hears is kept where the operator wrote it with a
``#! NOT HEARD`` note (a credit line, or a line the transcription missed --
only a person can tell which), and a run of heard words matching no line is
reported where it was heard. Nothing here changes a word: the lyrics are the
operator's, and the draft only proposes order, repeats and tags.

5. **Two strands at once become a proposed ``[simultaneously]`` block**, when
   the stereo vocal stem is given (``stereo=``). A transcript follows one
   voice: a counter-line sung under it is never transcribed, so the draft
   cannot hear it from the words. The stereo field can. A drafted section is
   proposed as two strands when **both** sides of the stereo field carry
   voice at once for a real share of it *and* the two sides' loudness moves
   independently -- a duet line sung together moves as one, and one voice,
   wherever it is panned, does not fill both sides on its own. The heard
   section becomes the block's spine with the operator's words; the second
   strand is a sub-block tagged with the singer whose solo lines sit on its
   side, holding the operator's words if the plain lyrics wrote them (an
   unheard written section straight after the spine) or a ``#!`` line asking
   for them. Every proposal names its evidence. ``@on`` anchors are not
   proposed: see ``docs/lyrics-drafting.md`` for why. Calibrated on one song
   (n=1); the stereo step needs numpy (the ``[stereo]`` extra), imported
   lazily.

Like ``draft_lyrics`` this module is a leaf for the drafter alone: only
``draft_lyrics`` imports it. It calls no model; the transcript is an input.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path

from music_video_maker.lyrics import DRAFT_HEADER_PREFIX
from music_video_maker.stereo_placement import (
    DEFAULT_THRESHOLD,
    HOP,
    INSTALL_HINT,
    N_FFT,
    SIDE_DB_MIN,
    StereoPlacementError,
    WavAudio,
    read_wav,
)

GROUP_HEADINGS = frozenset({"both", "all", "everyone", "everybody", "together", "tutti"})
"""Headings that mean every cast member sings the section."""

CLOSE_WORD_RATIO = 0.75
"""Two words at or above this :class:`difflib.SequenceMatcher` ratio count as
the same word heard (``freedoms`` / ``freedom``). Unmeasured beyond one song."""

COST_CLOSE = 0.25
COST_SUBSTITUTE = 1.0
COST_INSERT = 1.0
COST_DELETE = 1.0
COST_JUMP = 2.0
"""Starting any line other than the next one: what a repeat costs. Below a
three-word line's insertion cost, so a heard repeat of three or more words is
cheaper as a repeat than as unexplained singing; a two-word fragment heard on
its own is not placed as a repeat."""

EXTRA_RUN_MIN_WORDS = 3
"""A run of heard words matching no line is reported from this length (the
same 3-word floor ``transcript_witness`` uses: shorter runs are mostly
mishearings)."""

_HEADING_RE = re.compile(r"^(?P<head>[^:\[\]]{1,60}?)\s*:\s*(?P<rest>.*)$")
_NAME_SPLIT_RE = re.compile(r"\s*(?:&|,|\band\b)\s*", re.IGNORECASE)
_CAPITALISED_RE = re.compile(r"^[^\W\d_][\w'’.-]*$")


class StructuredDraftError(Exception):
    """A structured draft could not be written; the message says why."""


@dataclass(frozen=True)
class HeardWord:
    text: str
    start: float
    end: float


@dataclass(frozen=True)
class PlainLine:
    text: str
    section: int
    first_in_section: bool


@dataclass(frozen=True)
class PlainLyrics:
    lines: tuple[PlainLine, ...]
    section_tags: tuple[tuple[str, ...] | None, ...]
    cast: tuple[str, ...]

    def tag_of(self, line_index: int) -> tuple[str, ...] | None:
        return self.section_tags[self.lines[line_index].section]


@dataclass(frozen=True)
class Disagreement:
    written: str
    heard: str
    hearings: int


@dataclass(frozen=True)
class StructuredDraft:
    text: str
    """The draft body: every lyric line and ``#!`` note, without the header."""
    sung_lines: tuple[int, ...]
    """Index into the plain lines of every emitted line, in draft order."""
    unheard: tuple[str, ...]
    disagreements: tuple[Disagreement, ...]
    repeats: int
    two_strands: tuple[TwoStrandProposal, ...] = ()
    """Sections proposed as ``[simultaneously]`` blocks (only with ``stereo``)."""


# -- plain lyrics ---------------------------------------------------------- #


def _normalise(word: str) -> str:
    return re.sub(r"[^\w]", "", word.replace("’", "'").lower()).replace("_", "")


def _tokens(text: str) -> list[str]:
    return [t for t in (_normalise(w) for w in text.split()) if t]


def _resolve_heading(head: str, cast: Sequence[str]) -> tuple[str, ...] | None:
    head = head.strip()
    if not head or not cast:
        return None
    if head.lower() in GROUP_HEADINGS:
        return tuple(cast)
    names: list[str] = []
    for part in _NAME_SPLIT_RE.split(head):
        words = part.split()
        if not words:
            return None
        match = next(
            (
                c for c in cast
                if part.lower() == c.lower() or words[0].lower() == c.split()[0].lower()
            ),
            None,
        )
        if match is None:
            return None
        if match not in names:
            names.append(match)
    return tuple(names) or None


def _infer_cast(text: str) -> tuple[str, ...]:
    """Without ``--cast``: the first word of every heading that looks like a name."""
    names: list[str] = []
    for raw in text.splitlines():
        m = _HEADING_RE.match(raw.strip())
        if not m:
            continue
        for part in _NAME_SPLIT_RE.split(m["head"]):
            words = part.split()
            if (
                not words or len(words) > 3 or part.lower() in GROUP_HEADINGS
                or not all(_CAPITALISED_RE.match(w) and w[0].isupper() for w in words)
            ):
                continue
            if words[0] not in names:
                names.append(words[0])
    return tuple(names)


def parse_plain_lyrics(text: str, cast: Sequence[str] | None) -> PlainLyrics:
    """Split plain lyrics into lines and sections; prose headings become tags.

    A heading is ``Something:`` at the start of a line where ``Something``
    names cast members (full name, first name, or ``A & B``) or the whole cast
    (``Both``, ``All``). Anything else with a colon is a lyric. A blank line
    starts a new section with the same singers.
    """
    cast_names = tuple(c.strip() for c in cast if c.strip()) if cast else _infer_cast(text)
    lines: list[PlainLine] = []
    tags: list[tuple[str, ...] | None] = [None]
    section = 0
    new_section = True
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped:
            if lines and not new_section:
                section += 1
                tags.append(tags[-1])
                new_section = True
            continue
        heading = _HEADING_RE.match(stripped)
        tag = _resolve_heading(heading["head"], cast_names) if heading else None
        if tag is not None:
            if lines and not new_section:
                section += 1
                tags.append(tag)
            else:
                tags[-1] = tag
            new_section = True
            stripped = heading["rest"].strip()
            if not stripped:
                continue
        lines.append(PlainLine(text=stripped, section=section, first_in_section=new_section))
        new_section = False
    if not lines:
        raise StructuredDraftError("the plain lyrics have no lyric lines")
    return PlainLyrics(lines=tuple(lines), section_tags=tuple(tags), cast=cast_names)


# -- transcript ------------------------------------------------------------ #


def load_heard_words(path: Path) -> list[HeardWord]:
    """The voiced words of a ``draft_lyrics`` ``*.words.json``, in order."""
    payload = json.loads(Path(path).read_text())
    words = []
    for word in payload.get("words", []):
        if not word.get("voiced", True):
            continue
        for piece in str(word["text"]).split():
            if _normalise(piece):
                words.append(HeardWord(piece, float(word["start"]), float(word["end"])))
    return words


# -- alignment ------------------------------------------------------------- #


def _word_cost(written: str, heard: str) -> float:
    if written == heard:
        return 0.0
    if SequenceMatcher(None, written, heard).ratio() >= CLOSE_WORD_RATIO:
        return COST_CLOSE
    return COST_SUBSTITUTE


def _align(ops: list[str], line_of: list[int], starts: list[int], ends: list[int],
           heard: list[str]) -> list[tuple]:
    """Edit-distance alignment of heard words onto the written words, where the
    pointer may also jump from the end of any line to the start of any line.

    Returns the path as events, in order: ``("match", p, t, cost)``,
    ``("del", p)``, ``("ins", p, t)``, ``("jump", from_p, to_p)``.
    """
    inf = float("inf")
    n = len(ops)
    end_set = sorted(set(ends))
    start_set = sorted(set(starts))

    def closure(col: list[float], back: list, t: int) -> None:
        for _ in range(2):
            for p in range(n):
                if col[p] + COST_DELETE < col[p + 1]:
                    col[p + 1] = col[p] + COST_DELETE
                    back[p + 1] = (t, p, "del")
            best = min(end_set, key=lambda e: col[e])
            for q in start_set:
                if col[best] + COST_JUMP < col[q]:
                    col[q] = col[best] + COST_JUMP
                    back[q] = (t, best, "jump")

    col = [inf] * (n + 1)
    back: list[list] = [[None] * (n + 1)]
    col[0] = 0.0
    for q in start_set:
        if q:
            col[q] = COST_JUMP
            back[0][q] = (0, 0, "jump")
    closure(col, back[0], 0)
    columns = [col]
    for t, word in enumerate(heard, start=1):
        prev = columns[-1]
        new = [inf] * (n + 1)
        bk: list = [None] * (n + 1)
        for p in range(n + 1):
            here = prev[p]
            if here == inf:
                continue
            if here + COST_INSERT < new[p]:
                new[p] = here + COST_INSERT
                bk[p] = (t - 1, p, "ins")
            if p < n:
                cost = here + _word_cost(ops[p], word)
                if cost < new[p + 1]:
                    new[p + 1] = cost
                    bk[p + 1] = (t - 1, p, "match")
        closure(new, bk, t)
        columns.append(new)
        back.append(bk)

    final = columns[-1]
    p = min(range(n + 1), key=lambda i: final[i])
    t = len(heard)
    events: list[tuple] = []
    while back[t][p] is not None:
        pt, pp, kind = back[t][p]
        if kind == "match":
            events.append(("match", pp, pt, _word_cost(ops[pp], heard[pt])))
        elif kind == "ins":
            events.append(("ins", pp, pt))
        elif kind == "del":
            events.append(("del", pp))
        else:
            events.append(("jump", pp, p))
        t, p = pt, pp
    events.reverse()
    return events


@dataclass
class _Visit:
    line: int
    after_jump: bool
    status: dict[int, tuple[str, int | None]] = field(default_factory=dict)
    inserts: dict[int, list[int]] = field(default_factory=dict)
    first_t: int | None = None

    def heard_count(self) -> int:
        return sum(1 for kind, _ in self.status.values() if kind != "del")

    def matched_count(self) -> int:
        return sum(1 for kind, _ in self.status.values() if kind == "ok")


def _visits(events: list[tuple], line_of: list[int], starts: list[int],
            ) -> tuple[list[_Visit], list[list[int]]]:
    visits: list[_Visit] = []
    extras: list[list[int]] = []
    run: list[int] = []
    current: _Visit | None = None
    jumped = False

    def close_run() -> None:
        nonlocal run
        if run:
            extras.append(run)
            run = []

    for event in events:
        kind = event[0]
        if kind == "jump":
            jumped = True
            close_run()
            continue
        p = event[1]
        if kind == "ins":
            inside = (
                current is not None and p < len(line_of) and line_of[p] == current.line
                and p != starts[current.line]
            )
            if inside:
                close_run()
                current.inserts.setdefault(p - starts[current.line], []).append(event[2])
            else:
                run.append(event[2])
            continue
        close_run()
        line = line_of[p]
        if current is None or current.line != line or jumped:
            current = _Visit(line=line, after_jump=jumped)
            visits.append(current)
            jumped = False
        k = p - starts[line]
        if kind == "del":
            current.status[k] = ("del", None)
        else:
            current.status[k] = ("ok" if event[3] < COST_SUBSTITUTE else "sub", event[2])
            if current.first_t is None:
                current.first_t = event[2]
    close_run()
    return visits, extras


# -- two strands at once (stereo) ------------------------------------------ #

BOTH_SIDES_MIN = 0.30
"""Share of a section's voiced frames in which *both* pan sides carry voice
(each within :data:`SIDE_WITHIN_DB` of the frame's total) for it to count as
two voices at once. Measured (n=1): the two counter-line passes 0.43 and
0.43; solo lines panned to one side 0.01-0.12, wherever the mix put them; but
lines sung together 0.37-0.59 and one singer spread across both sides up to
0.59, which is why this alone is not the test."""

ENVELOPE_CORR_MAX = 0.35
"""The two sides' loudness envelopes (dB, smoothed over
:data:`ENVELOPE_SMOOTH_SECONDS`) must correlate *below* this over the voiced
frames: two strands singing different words rise and fall at different
times. Measured (n=1): the counter-line passes +0.07 and -0.03; every other
section that cleared :data:`BOTH_SIDES_MIN` -- lines sung together and one
singer spread across both sides -- +0.73 to +0.85."""

SIDE_WITHIN_DB = 12.0
"""A pan side carries voice in a frame when its energy is within this many dB
of the frame's total."""

VOICED_RANGE_DB = 40.0
"""Frames quieter than the section's loudest by more than this are not voiced."""

ENVELOPE_SMOOTH_SECONDS = 0.1

MIN_STRAND_SECONDS = 4.0
"""Shorter drafted sections are not judged: too few frames to call."""

BAND_HZ = (100.0, 4000.0)
"""The voice band the pan split is measured in."""

_SILENT_DBFS = -60.0


def _numpy():
    try:
        import numpy
    except ImportError as exc:
        raise StructuredDraftError(
            "proposing [simultaneously] blocks from the stereo stem needs numpy for its "
            f"STFT; install the extra: {INSTALL_HINT}"
        ) from exc
    return numpy


@dataclass(frozen=True)
class StrandMeasure:
    """What the stereo field says about one drafted section."""

    start: float
    end: float
    both_sides: float
    """Share of voiced frames with voice on both pan sides at once."""
    envelope_corr: float
    """Correlation of the two sides' loudness envelopes over voiced frames."""
    sample_corr: float
    """Plain L/R sample correlation (reported, not used to decide: on the
    measured song it was as low on five later one-strand sections)."""
    balance_db: float
    left_share: float
    right_share: float

    @property
    def two_strands(self) -> bool:
        return self.both_sides >= BOTH_SIDES_MIN and self.envelope_corr < ENVELOPE_CORR_MAX

    @property
    def quieter_side(self) -> str:
        return "right" if self.right_share < self.left_share else "left"


class _Stereo:
    """The stereo stem as float channels, read once."""

    def __init__(self, audio: WavAudio) -> None:
        if audio.channels != 2:
            raise StructuredDraftError(
                f"{audio.path} has {audio.channels} channel(s); proposing two strands "
                "needs the stereo vocal stem"
            )
        np = _numpy()
        self.np = np
        self.audio = audio
        raw = np.frombuffer(audio.samples, dtype=np.dtype(audio.samples.typecode))
        self.x = raw.reshape(-1, 2)

    def channels(self, start: float, end: float):
        a, b = self.audio.frame_at(start), self.audio.frame_at(end)
        chunk = self.x[a:b].astype(self.np.float64) / self.audio.scale
        return chunk[:, 0], chunk[:, 1]

    def balance_db(self, start: float, end: float) -> float | None:
        left, right = self.channels(start, end)
        if not len(left):
            return None
        pl, pr = float((left * left).mean()), float((right * right).mean())
        if max(pl, pr) <= 10 ** (_SILENT_DBFS / 10) or min(pl, pr) <= 0:
            return None
        return 10 * math.log10(pl / pr)

    def measure(self, start: float, end: float) -> StrandMeasure | None:
        np = self.np
        left, right = self.channels(start, end)
        if len(left) < N_FFT * 4:
            return None
        window = np.hanning(N_FFT + 1)[:-1]
        view_l = np.lib.stride_tricks.sliding_window_view(left, N_FFT)[::HOP]
        view_r = np.lib.stride_tricks.sliding_window_view(right, N_FFT)[::HOP]
        rate = self.audio.sample_rate
        lo = max(1, int(BAND_HZ[0] * N_FFT / rate))
        hi = min(N_FFT // 2 + 1, int(BAND_HZ[1] * N_FFT / rate) + 1)
        e_left = np.empty(len(view_l))
        e_right = np.empty(len(view_l))
        total = np.empty(len(view_l))
        for b0 in range(0, len(view_l), 1024):
            sl = np.abs(np.fft.rfft(view_l[b0:b0 + 1024] * window, axis=1))[:, lo:hi]
            sr = np.abs(np.fft.rfft(view_r[b0:b0 + 1024] * window, axis=1))[:, lo:hi]
            pan = sr / (sl + sr + 1e-12)
            power = sl * sl + sr * sr
            e_left[b0:b0 + 1024] = (power * (pan < 1.0 - DEFAULT_THRESHOLD)).sum(axis=1)
            e_right[b0:b0 + 1024] = (power * (pan > DEFAULT_THRESHOLD)).sum(axis=1)
            total[b0:b0 + 1024] = power.sum(axis=1)
        tiny = 1e-20
        pl, pr = float((left * left).mean()), float((right * right).mean())
        total_db = 10 * np.log10(total + tiny)
        voiced = total_db > total_db.max() - VOICED_RANGE_DB
        if voiced.sum() < 8 or 10 * math.log10(max(pl, pr) + tiny) < _SILENT_DBFS:
            return None
        within = 10 ** (-SIDE_WITHIN_DB / 10)
        both = (e_left > within * total) & (e_right > within * total) & voiced
        k = max(1, round(ENVELOPE_SMOOTH_SECONDS * rate / HOP))
        kernel = np.ones(k) / k
        env_l = 10 * np.log10(np.convolve(e_left, kernel, "same") + tiny)[voiced]
        env_r = 10 * np.log10(np.convolve(e_right, kernel, "same") + tiny)[voiced]
        if env_l.std() > 0 and env_r.std() > 0:
            env_corr = float(np.corrcoef(env_l, env_r)[0, 1])
        else:
            env_corr = 1.0
        voiced_total = float(total[voiced].sum())
        if left.std() > 0 and right.std() > 0:
            sample_corr = float(np.corrcoef(left, right)[0, 1])
        else:
            sample_corr = 1.0
        return StrandMeasure(
            start=start,
            end=end,
            both_sides=float(both.sum() / voiced.sum()),
            envelope_corr=env_corr,
            sample_corr=sample_corr,
            balance_db=10 * math.log10((pl + tiny) / (pr + tiny)),
            left_share=float(e_left[voiced].sum()) / voiced_total,
            right_share=float(e_right[voiced].sum()) / voiced_total,
        )


@dataclass(frozen=True)
class DraftSection:
    """One drafted section: a run of heard lines under one tag."""

    start: float
    end: float
    tag: tuple[str, ...] | None
    lines: tuple[int, ...]
    """Plain line indices, in sung order."""


@dataclass(frozen=True)
class TwoStrandProposal:
    section: DraftSection
    measure: StrandMeasure
    side: str
    """The pan side the second strand sits on."""
    singer: tuple[str, ...]
    singer_note: str
    words: tuple[int, ...]
    """Plain line indices holding the second strand's words; empty: not written."""


def _side_of(balance: float | None) -> str | None:
    if balance is None or abs(balance) < SIDE_DB_MIN:
        return None
    return "left" if balance > 0 else "right"


def _second_singer(
    stereo: _Stereo, sections: Sequence[DraftSection], side: str,
    spine: tuple[str, ...] | None, cast: Sequence[str],
) -> tuple[tuple[str, ...], str]:
    """Who sits on ``side``: the singer(s) whose own solo sections sit there."""
    there: dict[str, list[float]] = {}
    for sec in sections:
        if not sec.tag or len(sec.tag) != 1:
            continue
        if _side_of(stereo.balance_db(sec.start, sec.end)) == side:
            there.setdefault(sec.tag[0], []).append(sec.start)
    if not there:
        fallback = spine or tuple(cast)
        return fallback, (
            f"nobody's solo lines sit on the {side}, so the singer here is a guess "
            f"({_tag_text(fallback).strip() or 'untagged'}): write who sings it"
        )
    order = {name: n for n, name in enumerate(cast)}
    ranked = sorted(there, key=lambda n: (-len(there[n]), order.get(n, len(order))))
    best = ranked[0]
    times = ", ".join(_clock(t) for t in there[best])
    absent = [c for c in cast if c not in there]
    note = f"on the {side}, where {best}'s solo lines sit ({times})"
    if len(ranked) > 1:
        note += "; " + ", ".join(ranked[1:]) + " also sang solo there: check who sings it"
    elif absent:
        note += f"; {' and '.join(absent)}'s never do"
    return (best,), note


def _written_strand(plain: PlainLyrics, spine: Sequence[int], heard: set[int]) -> tuple[int, ...]:
    """Unheard lines written as their own section straight after the spine's."""
    last = max(spine)
    k = last + 1
    if k >= len(plain.lines) or k in heard or not plain.lines[k].first_in_section:
        return ()
    out = []
    while k < len(plain.lines) and k not in heard:
        out.append(k)
        k += 1
    return tuple(out)


def propose_two_strands(
    stereo: WavAudio, sections: Sequence[DraftSection], plain: PlainLyrics,
    heard_lines: set[int],
) -> dict[int, TwoStrandProposal]:
    """The drafted sections the stereo field says hold two strands, by index."""
    st = _Stereo(stereo)
    proposals: dict[int, TwoStrandProposal] = {}
    for n, sec in enumerate(sections):
        if sec.end - sec.start < MIN_STRAND_SECONDS:
            continue
        m = st.measure(sec.start, sec.end)
        if m is None or not m.two_strands:
            continue
        side = m.quieter_side
        singer, note = _second_singer(st, sections, side, sec.tag, plain.cast)
        proposals[n] = TwoStrandProposal(
            section=sec, measure=m, side=side, singer=singer, singer_note=note,
            words=_written_strand(plain, sec.lines, heard_lines),
        )
    return proposals


# -- drafting -------------------------------------------------------------- #


def _clock(seconds: float) -> str:
    whole = int(seconds)
    return f"{whole // 60}:{whole % 60:02d}"


def _tag_text(tag: tuple[str, ...] | None) -> str:
    return f"[{' & '.join(tag)}] " if tag else ""


def _bare(word: str) -> str:
    return re.sub(r"[^\w'’]", "", word).lower()


def _heard_rendering(visit: _Visit, n_words: int, heard: list[HeardWord]) -> str:
    out: list[str] = []
    for k in range(n_words):
        out += [_bare(heard[t].text) for t in visit.inserts.get(k, [])]
        kind, t = visit.status.get(k, ("del", None))
        if t is not None:
            out.append(_bare(heard[t].text))
    return " ".join(w for w in out if w)


def _disagreement(
    visits: list[_Visit], n_words: int, written: str, heard: list[HeardWord],
) -> Disagreement | None:
    """A disagreement every full hearing of the line agrees on, or None."""
    full = [v for v in visits if v.heard_count() * 2 >= n_words]
    if len(full) < 2:
        return None

    def heard_at(v: _Visit, k: int) -> str | None:
        kind, t = v.status.get(k, ("del", None))
        if kind == "ok":
            return "="
        return None if t is None else _normalise(heard[t].text)

    consistent = False
    for k in range(n_words):
        seen = {heard_at(v, k) for v in full}
        if len(seen) == 1 and "=" not in seen:
            consistent = True
            break
    if not consistent:
        for k in range(1, n_words):
            seen = {
                tuple(_normalise(heard[t].text) for t in v.inserts.get(k, [])) for v in full
            }
            if len(seen) == 1 and seen != {()}:
                consistent = True
                break
    if not consistent:
        return None
    return Disagreement(
        written=written, heard=_heard_rendering(full[0], n_words, heard), hearings=len(full)
    )


def _sections(
    visits: list[_Visit], plain: PlainLyrics, heard: list[HeardWord],
) -> tuple[list[bool], list[int], list[DraftSection]]:
    """Which visits open a section, each visit's section, and the sections."""
    boundaries: list[bool] = []
    section_of: list[int] = []
    groups: list[list[_Visit]] = []
    previous: int | None = None
    for v in visits:
        line = plain.lines[v.line]
        boundary = v.after_jump or line.first_in_section or previous != v.line - 1
        if boundary or not groups:
            groups.append([])
        groups[-1].append(v)
        boundaries.append(boundary)
        section_of.append(len(groups) - 1)
        previous = v.line
    sections = []
    for group in groups:
        ts = [t for v in group for _, t in v.status.values() if t is not None]
        sections.append(DraftSection(
            start=heard[min(ts)].start,
            end=heard[max(ts)].end,
            tag=plain.tag_of(group[0].line),
            lines=tuple(v.line for v in group),
        ))
    return boundaries, section_of, sections


def _evidence_notes(pr: TwoStrandProposal) -> list[str]:
    m, p = pr.measure, DRAFT_HEADER_PREFIX
    louder = "left" if pr.side == "right" else "right"
    return [
        f"{p} {_clock(m.start)}-{_clock(m.end)} TWO STRANDS AT ONCE? In the stereo stem both "
        f"sides carry voice together in {m.both_sides:.0%} of this section (needs "
        f"{BOTH_SIDES_MIN:.0%}),",
        f"{p} and the two sides rise and fall independently (loudness correlation "
        f"{m.envelope_corr:+.2f}, needs under {ENVELOPE_CORR_MAX:+.2f}: one line sung together "
        f"moves as one). L/R correlation {m.sample_corr:+.2f}, balance {m.balance_db:+.1f} dB.",
        f"{p} The transcript follows the louder {louder} side; the quieter {pr.side} side "
        "carries a strand it did not hear. Proposed as a [simultaneously] block, your words "
        "as its spine.",
        f"{p} Listen: if only one strand is sung here, delete the [simultaneously] and "
        "[/simultaneously] lines and the second sub-block; the spine and its tag stay.",
    ]


def draft_structure(
    plain: PlainLyrics, heard: Sequence[HeardWord], *, stereo: WavAudio | None = None,
) -> StructuredDraft:
    """Place the operator's lines on the transcript and render the draft body.

    With ``stereo`` (the stereo vocal stem), sections the stereo field says
    hold two strands at once are proposed as ``[simultaneously]`` blocks;
    without it, or when none is found, the draft is exactly what it was.
    """
    heard = list(heard)
    if not heard:
        raise StructuredDraftError("the transcript has no heard words to place the lyrics by")
    ops: list[str] = []
    line_of: list[int] = []
    starts: list[int] = []
    ends: list[int] = []
    n_words: list[int] = []
    for i, line in enumerate(plain.lines):
        tokens = _tokens(line.text) or [_normalise(line.text) or "_"]
        starts.append(len(ops))
        ops += tokens
        line_of += [i] * len(tokens)
        ends.append(len(ops))
        n_words.append(len(tokens))
    events = _align(ops, line_of, starts, ends, [_normalise(w.text) for w in heard])
    visits, extras = _visits(events, line_of, starts)
    visits = [v for v in visits if v.matched_count() > 0]

    by_line: dict[int, list[_Visit]] = {}
    for v in visits:
        by_line.setdefault(v.line, []).append(v)
    disagreements = {
        i: d for i in by_line
        if (d := _disagreement(by_line[i], n_words[i], plain.lines[i].text, heard))
    }
    boundaries, section_of, sections = _sections(visits, plain, heard)
    proposals = (
        propose_two_strands(stereo, sections, plain, set(by_line)) if stereo is not None else {}
    )
    strand_words = {k for pr in proposals.values() for k in pr.words}
    unheard = [i for i in range(len(plain.lines)) if i not in by_line and i not in strand_words]
    before: dict[int | None, list[int]] = {}
    for i in unheard:
        anchor = next((j for j in range(i + 1, len(plain.lines)) if j in by_line), None)
        before.setdefault(anchor, []).append(i)
    extra_notes = [
        (heard[run[0]].start, " ".join(_bare(heard[t].text) for t in run))
        for run in extras if len(run) >= EXTRA_RUN_MIN_WORDS
    ]

    out: list[str] = []
    sung: list[int] = []
    emitted: set[int] = set()
    first_time: dict[int, float] = {}
    flagged: set[int] = set()
    repeats = 0
    p = DRAFT_HEADER_PREFIX
    block: TwoStrandProposal | None = None

    def put(text: str) -> None:
        out.append(f"  {text}" if block is not None else text)

    def close_block() -> None:
        nonlocal block
        if block is None:
            return
        pr, block = block, None
        out.append(f"  [{' & '.join(pr.singer) or '?'}]")
        out.append(f"  {p} second strand: {pr.singer_note}.")
        if pr.words:
            out.append(
                f"  {p} its words are the lines you wrote after this section, which the "
                "transcript never heard (it follows the louder strand): check them."
            )
            out.extend(f"  {plain.lines[k].text}" for k in pr.words)
        else:
            out.append(
                f"  {p} WRITE THE SECOND STRAND'S WORDS HERE: your plain lyrics do not have "
                "them. Until a lyric line stands here, Stage 1 refuses the block."
            )
        out.append("[/simultaneously]")

    def emit_unheard(i: int) -> None:
        line = plain.lines[i]
        put(
            f"{p} NOT HEARD anywhere in the transcript: a title or credit line, or a line "
            "the transcription missed? Delete it if it is not sung."
        )
        put(_tag_text(plain.tag_of(i) if line.first_in_section else None) + line.text)
        sung.append(i)

    def flush_extras(until: float | None) -> None:
        while extra_notes and (until is None or extra_notes[0][0] <= until):
            when, words = extra_notes.pop(0)
            put(
                f'{p} {_clock(when)} HEARD BUT NOT IN YOUR LYRICS: "{words}" -- a line '
                "the plain lyrics left out, a counter-line, or a mishearing."
            )

    for n, v in enumerate(visits):
        i = v.line
        when = heard[v.first_t].start if v.first_t is not None else 0.0
        boundary = boundaries[n]
        if boundary:
            close_block()
        flush_extras(when)
        if i not in emitted:
            for u in before.pop(i, []):
                emit_unheard(u)
        line = plain.lines[i]
        if i in disagreements and i not in flagged:
            d = disagreements[i]
            put(
                f'{p} HEARD DIFFERENTLY in {d.hearings} of {d.hearings} hearings: you wrote '
                f'"{d.written}", the transcript hears "{d.heard}". Your words are kept; '
                "change them only if the transcript is right."
            )
            flagged.add(i)
        heard_words = v.heard_count()
        if heard_words * 2 < n_words[i]:
            put(
                f"{p} {_clock(when)} only {heard_words} of {n_words[i]} words heard here: "
                "a partial repeat? The line is written whole; cut it to what is sung."
            )
        if boundary:
            if i in emitted:
                repeats += 1
                tag = plain.tag_of(i)
                singer = f"singer {_tag_text(tag).strip()} " if tag else "singer "
                out.append(
                    f'{p} {_clock(when)} NEW -- repeat of "{line.text}" (first sung at '
                    f"{_clock(first_time[i])}), not written out in your lyrics; "
                    f"{singer}copied from its first occurrence -- check who sings it here."
                )
            else:
                out.append(f"{p} {_clock(when)}")
            proposal = proposals.get(section_of[n])
            if proposal is None:
                out.append(_tag_text(plain.tag_of(i)) + line.text)
            else:
                out += _evidence_notes(proposal)
                out.append("[simultaneously]")
                block = proposal
                put(f"[{' & '.join(plain.tag_of(i) or ()) or '?'}]")
                put(line.text)
        else:
            put(line.text)
        sung.append(i)
        emitted.add(i)
        first_time.setdefault(i, when)
    close_block()
    for anchor in sorted(before, key=lambda a: -1 if a is None else a):
        for u in before[anchor]:
            emit_unheard(u)
    flush_extras(None)

    return StructuredDraft(
        text="\n".join(out) + "\n",
        sung_lines=tuple(sung),
        unheard=tuple(plain.lines[i].text for i in unheard),
        disagreements=tuple(disagreements[i] for i in sorted(disagreements)),
        repeats=repeats,
        two_strands=tuple(proposals[k] for k in sorted(proposals)),
    )


# -- writing --------------------------------------------------------------- #


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_structured_draft(
    lyrics: Path,
    words: Path,
    out: Path,
    *,
    cast: Sequence[str] | None = None,
    force: bool = False,
    stereo: Path | None = None,
) -> StructuredDraft:
    """Write the structured draft for ``lyrics`` placed by ``words`` to ``out``.

    ``stereo`` (the stereo vocal stem) lets the draft propose
    ``[simultaneously]`` blocks where two strands sing at once."""
    lyrics, words, out = Path(lyrics), Path(words), Path(out)
    if not lyrics.is_file():
        raise StructuredDraftError(f"no plain lyrics at {lyrics}")
    if not words.is_file():
        raise StructuredDraftError(
            f"no transcript at {words}; draft one from the vocal stem with --stem, "
            "which writes it as *.words.json"
        )
    if out.exists() and not force:
        raise StructuredDraftError(
            f"{out} already exists; it may hold corrections. Pass --force to overwrite it"
        )
    audio = None
    if stereo is not None:
        try:
            audio = read_wav(stereo)
        except StereoPlacementError as exc:
            raise StructuredDraftError(str(exc)) from exc
    plain = parse_plain_lyrics(lyrics.read_text(), cast)
    draft = draft_structure(plain, load_heard_words(words), stereo=audio)
    model = json.loads(words.read_text()).get("model", "unknown")
    p = DRAFT_HEADER_PREFIX
    written = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    header = [
        f"{p} STRUCTURED DRAFT LYRICS -- your plain lyrics placed on a transcript of the "
        "vocal stem, NOT yet reviewed (#129).",
        f"{p} Stage 1 refuses this file while any line starting {p!r} remains.",
        f"{p} Every lyric line is yours, verbatim. The draft chose only the order, the "
        "repeats, the singer tags and the notes.",
        f"{p} Each '{p} m:ss' line says where a section was heard: listen from there, fix "
        "what is wrong,",
        f"{p} then delete every line starting {p!r} -- that is the act that says \"I have "
        "reviewed this\".",
        f"{p} plain lyrics: {lyrics.name}   sha256: {_sha256(lyrics)}",
        f"{p} transcript: {words.name}   model: {model}",
        f"{p} cast: {', '.join(plain.cast) or '(none)'}",
        f"{p} written: {written}",
    ]
    if stereo is not None:
        header[-1:-1] = [
            f"{p} stereo stem: {Path(stereo).name}   {len(draft.two_strands)} section(s) "
            "proposed as [simultaneously] blocks (two strands at once; n=1 calibration)",
        ]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(header) + "\n\n" + draft.text)
    return draft
