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

Like ``draft_lyrics`` this module is a leaf for the drafter alone: only
``draft_lyrics`` imports it. It calls no model; the transcript is an input.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path

from music_video_maker.lyrics import DRAFT_HEADER_PREFIX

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


def draft_structure(plain: PlainLyrics, heard: Sequence[HeardWord]) -> StructuredDraft:
    """Place the operator's lines on the transcript and render the draft body."""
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
    unheard = [i for i in range(len(plain.lines)) if i not in by_line]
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

    def emit_unheard(i: int) -> None:
        line = plain.lines[i]
        out.append(
            f"{p} NOT HEARD anywhere in the transcript: a title or credit line, or a line "
            "the transcription missed? Delete it if it is not sung."
        )
        out.append(_tag_text(plain.tag_of(i) if line.first_in_section else None) + line.text)
        sung.append(i)

    def flush_extras(until: float | None) -> None:
        while extra_notes and (until is None or extra_notes[0][0] <= until):
            when, words = extra_notes.pop(0)
            out.append(
                f'{p} {_clock(when)} HEARD BUT NOT IN YOUR LYRICS: "{words}" -- a line '
                "the plain lyrics left out, a counter-line, or a mishearing."
            )

    previous: int | None = None
    for v in visits:
        i = v.line
        when = heard[v.first_t].start if v.first_t is not None else 0.0
        flush_extras(when)
        if i not in emitted:
            for u in before.pop(i, []):
                emit_unheard(u)
        line = plain.lines[i]
        boundary = v.after_jump or line.first_in_section or previous != i - 1
        if i in disagreements and i not in flagged:
            d = disagreements[i]
            out.append(
                f'{p} HEARD DIFFERENTLY in {d.hearings} of {d.hearings} hearings: you wrote '
                f'"{d.written}", the transcript hears "{d.heard}". Your words are kept; '
                "change them only if the transcript is right."
            )
            flagged.add(i)
        heard_words = v.heard_count()
        if heard_words * 2 < n_words[i]:
            out.append(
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
            out.append(_tag_text(plain.tag_of(i)) + line.text)
        else:
            out.append(line.text)
        sung.append(i)
        emitted.add(i)
        first_time.setdefault(i, when)
        previous = i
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
) -> StructuredDraft:
    """Write the structured draft for ``lyrics`` placed by ``words`` to ``out``."""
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
    plain = parse_plain_lyrics(lyrics.read_text(), cast)
    draft = draft_structure(plain, load_heard_words(words))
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
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(header) + "\n\n" + draft.text)
    return draft
