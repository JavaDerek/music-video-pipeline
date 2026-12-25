"""Pure AbleSet Locator notation (issue #125, released Stories 1–3).

Source: released Locator Notation, modified 2026-02-08, read 2026-11-21;
latest listed AbleSet release 3.1.9. Unverified against a real set or AbleSet.
See docs/ableset-notation.md for grammar limits and QUESTIONS.md Q125-1.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Literal

from music_video_maker.markers import Marker, MarkerTrack

logger = logging.getLogger(__name__)

SING_TAG = "sing"
"""``> Verse 1 #sing`` marks a sung section (QUESTIONS.md Q125-2). AbleSet gives
the tag no meaning of its own; tags are its extension point."""

LocatorKind = Literal[
    "song",
    "non_song",
    "section",
    "quick_jump_section",
    "stop",
    "autostop",
    "song_end",
    "ignored",
    "unrecognised",
]

COLOURS = frozenset(
    [
        "gray",
        "red",
        "orange",
        "amber",
        "yellow",
        "lime",
        "green",
        "emerald",
        "teal",
        "cyan",
        "sky",
        "blue",
        "indigo",
        "violet",
        "purple",
        "fuchsia",
        "pink",
        "rose",
    ]
)
FLAGS = frozenset({"+LOOP", "+LOOPFULL", "+PAUSE", "+SKIP", "+END", "+JUMP", "+STAY"})
ANNOTATION = re.compile(r"\{[^{}]*\}|\[[^\[\]]*\]|(?<!\S)[#+][^\s{}\[\]]+")


@dataclass(frozen=True)
class ParsedLocator:
    kind: LocatorKind
    name: str
    original: str
    description: str | None = None
    tags: tuple[str, ...] = ()
    duration_seconds: int | None = None
    colour: str | None = None
    flags: tuple[str, ...] = ()
    stop_before: bool = False
    transition: str | None = None
    classes: tuple[str, ...] = ()
    other_brackets: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


def _duration(text: str) -> int | None:
    # The published duration example is M:SS. Other formats remain visible;
    # bounding digits also avoids Python's huge-int conversion exception.
    if not re.fullmatch(r"[0-9]{1,9}:[0-5][0-9]", text):
        return None
    minutes, seconds = text.split(":")
    return int(minutes) * 60 + int(seconds)


def _annotation_spans(text: str) -> tuple[list[tuple[int, int]], bool]:
    """Find whole bracket/brace scopes without interpreting text inside them.

    Nested same-kind delimiters have no documented meaning. An incomplete or
    nested scope makes the whole locator's metadata ambiguous; preserve it.
    """
    spans: list[tuple[int, int]] = []
    index = 0
    while index < len(text):
        opener = text[index]
        if opener in "]}":
            return spans, True
        if opener not in "[{":
            index += 1
            continue
        closer = "]" if opener == "[" else "}"
        end = text.find(closer, index + 1)
        if end < 0 or opener in text[index + 1 : end]:
            return spans, True
        spans.append((index, end + 1))
        index = end + 1
    return spans, False


def parse_locator(text: str) -> ParsedLocator:
    """Parse a string without I/O or exceptions; unknown text stays visible.

    Multiple scalar annotations have no documented precedence: preserve them,
    leave that field unset and warn. Tags deduplicate without regard to case.
    Unknown flags are retained both in flags and in the visible name.
    """
    name = text.strip()
    if name.startswith("*"):
        clean = name[1:].strip()
        return ParsedLocator(
            "ignored", clean, text, warnings=() if clean else ("Empty display name",)
        )

    warnings: list[str] = []
    scopes, malformed = _annotation_spans(name)
    if malformed:
        # A known content prefix still identifies the kind; nothing within a
        # malformed annotation is silently consumed as metadata or control.
        kind: LocatorKind = "song"
        if name.startswith(">>"):
            kind, name = "quick_jump_section", name[2:].strip()
        elif name.startswith(">"):
            kind, name = "section", name[1:].strip()
        return ParsedLocator(
            kind, name, text, warnings=("Malformed annotation preserved without interpretation",)
        )
    transition = None
    visible = list(name)
    for start, end in scopes:
        visible[start:end] = " " * (end - start)
    unscoped = "".join(visible)
    if ">>>" in unscoped:
        split = unscoped.index(">>>")
        origin, target = name[:split], name[split + 3 :]
        if origin.strip() and target.strip() and ">>>" not in target:
            name, transition = origin.strip(), target.strip()
        else:
            return ParsedLocator(
                "unrecognised", name, text, warnings=("Ambiguous transition notation preserved",)
            )

    kind = "song"
    stop_before = False
    if name.startswith(">>"):
        kind, name = "quick_jump_section", name[2:].strip()
    elif name.startswith(">"):
        kind, name = "section", name[1:].strip()
    elif name.startswith("."):
        if name[1:].lstrip().startswith(">"):
            return ParsedLocator(
                "unrecognised", name, text, warnings=("Dot on section is undocumented",)
            )
        stop_before, name = True, name[1:].strip()

    tags: list[str] = []
    flags: list[str] = []
    classes: list[str] = []
    brackets: list[str] = []
    seen_tags: set[str] = set()
    scalar: dict[str, list[tuple[re.Match[str], str | int]]] = {}
    removed: list[tuple[int, int]] = []
    non_song = False
    leading_unknown_bracket = False

    for match in ANNOTATION.finditer(name):
        token = match.group()
        if token.startswith("{"):
            scalar.setdefault("description", []).append((match, token[1:-1]))
        elif token.startswith("#") and len(token) > 1:
            tag = token[1:]
            if tag.casefold() not in seen_tags:
                tags.append(tag)
                seen_tags.add(tag.casefold())
            removed.append(match.span())
        elif token.startswith("+"):
            flags.append(token)
            if token in FLAGS or re.fullmatch(r"\+LOOP(?:FULL)?:[1-9][0-9]{0,8}", token):
                removed.append(match.span())
            else:
                warnings.append(f"Undocumented flag preserved: {token}")
        else:
            value = token[1:-1]
            duration = _duration(value)
            if duration is not None:
                scalar.setdefault("duration_seconds", []).append((match, duration))
            elif value.casefold() in COLOURS:
                scalar.setdefault("colour", []).append((match, value.casefold()))
            elif value == "nosong" and kind == "song":
                non_song = True
                removed.append(match.span())
            elif re.fullmatch(r"\.[A-Za-z_][A-Za-z_0-9-]*", value):
                classes.append(value[1:])
                removed.append(match.span())
            else:
                brackets.append(value)
                leading_unknown_bracket |= match.start() == 0
                warnings.append(f"Unknown bracketed text preserved: {token}")

    values: dict[str, str | int] = {}
    for field, occurrences in scalar.items():
        if len(occurrences) == 1:
            match, value = occurrences[0]
            values[field] = value
            removed.append(match.span())
        else:
            warnings.append(f"Multiple {field} annotations have no documented precedence")

    # Consume whitespace immediately before removed annotations. This preserves
    # internal spacing in literal text and leaves a single existing separator
    # when an annotation occurs between words.
    for start, end in sorted(removed, reverse=True):
        while start > 0 and name[start - 1].isspace():
            start -= 1
        name = name[:start] + name[end:]
    name = name.strip()
    residual = ANNOTATION.sub("", name)
    if any(char in residual for char in "{}[]<>#+"):
        warnings.append("Undocumented or unbalanced notation preserved")
    if leading_unknown_bracket:
        kind = "unrecognised"
        warnings.append("Possible ClyphX locator preserved per Q125-1")
    elif kind == "song":
        if name in {"STOP", "AUTOSTOP", "SONG END"} and not stop_before:
            kind = {"STOP": "stop", "AUTOSTOP": "autostop", "SONG END": "song_end"}[name]
        elif non_song:
            kind = "non_song"
    if not name:
        warnings.append("Empty display name")
    if name.startswith("Sing:"):
        warnings.append("Withdrawn Sing: convention; this is an ordinary song (issue #125)")
    return ParsedLocator(
        kind=kind,
        name=name,
        original=text,
        description=values.get("description"),  # type: ignore[arg-type]
        tags=tuple(tags),
        duration_seconds=values.get("duration_seconds"),  # type: ignore[arg-type]
        colour=values.get("colour"),  # type: ignore[arg-type]
        flags=tuple(flags),
        stop_before=stop_before,
        transition=transition,
        classes=tuple(classes),
        other_brackets=tuple(brackets),
        warnings=tuple(warnings),
    )


@dataclass(frozen=True)
class PositionedLocator:
    time: float
    locator: ParsedLocator


@dataclass(frozen=True)
class Section:
    start: float
    end: float
    locator: ParsedLocator

    @property
    def name(self) -> str:
        return self.locator.name

    @property
    def quick_jump(self) -> bool:
        return self.locator.kind == "quick_jump_section"

    @property
    def tags(self) -> tuple[str, ...]:
        return self.locator.tags

    @property
    def flags(self) -> tuple[str, ...]:
        return self.locator.flags


@dataclass(frozen=True)
class Song:
    start: float
    end: float
    locator: ParsedLocator
    sections: tuple[Section, ...]

    @property
    def name(self) -> str:
        return self.locator.name

    @property
    def stop_before(self) -> bool:
        return self.locator.stop_before

    @property
    def non_song(self) -> bool:
        return self.locator.kind == "non_song"


@dataclass(frozen=True)
class ControlPoint:
    time: float
    instruction: str
    locator: ParsedLocator


@dataclass(frozen=True)
class StructuredSet:
    entries: tuple[Song, ...]
    controls: tuple[ControlPoint, ...]
    ignored: tuple[PositionedLocator, ...]
    orphans: tuple[PositionedLocator, ...]
    unrecognised: tuple[PositionedLocator, ...]
    warnings: tuple[str, ...]

    @property
    def songs(self) -> tuple[Song, ...]:
        return tuple(entry for entry in self.entries if not entry.non_song)

    @property
    def non_songs(self) -> tuple[Song, ...]:
        return tuple(entry for entry in self.entries if entry.non_song)


def structure_locators(
    locators: MarkerTrack | Iterable[Marker],
    *,
    end_time: float,
) -> StructuredSet:
    """Structure authored arrangement positions, retaining playback as metadata.

    Times may be in any one consistent unit (seconds here, beats for a show
    stand-in); only their order and equality are used. The output keeps the
    caller's unit. ``duration_seconds`` from ``[m:ss]`` notation is always seconds.

    STOP, AUTOSTOP and SONG END terminate content. +END, skips, loops,
    transitions and displayed durations never re-cut authored arrangement spans.
    Invalid timeline coordinates raise ValueError rather than guessing.
    """
    if not math.isfinite(end_time) or end_time < 0:
        raise ValueError("end_time must be finite and nonnegative")
    markers = list(locators.markers if isinstance(locators, MarkerTrack) else locators)
    if any(not math.isfinite(m.time) or not 0 <= m.time <= end_time for m in markers):
        raise ValueError("Locator times must be finite and within the arrangement")
    markers.sort(key=lambda marker: marker.time)
    if any(a.time == b.time for a, b in zip(markers, markers[1:], strict=False)):
        raise ValueError("Two Locators have the same time; no precedence is inferred")

    entries: list[Song] = []
    controls: list[ControlPoint] = []
    ignored: list[PositionedLocator] = []
    orphans: list[PositionedLocator] = []
    unrecognised: list[PositionedLocator] = []
    warnings: list[str] = []
    current: PositionedLocator | None = None
    sections: list[PositionedLocator] = []

    def finish(time: float) -> None:
        nonlocal current
        if current is not None:
            ends = [section.time for section in sections[1:]] + [time]
            entries.append(
                Song(
                    current.time,
                    time,
                    current.locator,
                    tuple(
                        Section(s.time, end, s.locator)
                        for s, end in zip(sections, ends, strict=False)
                    ),
                )
            )
        current = None
        sections.clear()

    for marker in markers:
        locator = parse_locator(marker.label)
        point = PositionedLocator(marker.time, locator)
        warnings.extend(f"{marker.time}: {message}" for message in locator.warnings)
        if locator.kind == "ignored":
            ignored.append(point)
            continue
        if locator.kind == "unrecognised":
            unrecognised.append(point)
            continue
        if locator.kind in {"song", "non_song"}:
            finish(marker.time)
            current = point
        elif locator.kind in {"section", "quick_jump_section"}:
            if current is None:
                orphans.append(point)
                warnings.append(f"{marker.time}: orphan section {locator.name!r}")
            else:
                sections.append(point)
        else:
            finish(marker.time)
            controls.append(ControlPoint(marker.time, locator.name, locator))
        if locator.stop_before:
            controls.append(ControlPoint(marker.time, "stop_before", locator))
        controls.extend(ControlPoint(marker.time, flag, locator) for flag in locator.flags)
        if locator.transition is not None:
            controls.append(ControlPoint(marker.time, f">>> {locator.transition}", locator))
    finish(end_time)
    return StructuredSet(
        tuple(entries),
        tuple(controls),
        tuple(ignored),
        tuple(orphans),
        tuple(unrecognised),
        tuple(warnings),
    )


def _has_tag(locator: ParsedLocator, tag: str) -> bool:
    key = tag.casefold()
    return any(value.casefold() == key for value in locator.tags)


def tagged_spans(structured: StructuredSet, tag: str) -> tuple[tuple[float, float], ...]:
    """Return matching section arrangement spans; no tag has a reserved meaning."""
    return tuple(
        (section.start, section.end)
        for entry in structured.entries
        for section in entry.sections
        if _has_tag(section.locator, tag)
    )


@dataclass(frozen=True)
class SungSpan:
    """One stretch of singing: one tagged section, or several that touch."""

    start: float
    end: float | None
    """``None`` when nothing in the set ends the last section and no
    ``end_time`` was given."""
    names: tuple[str, ...]
    song: str
    song_start: float

    @property
    def start_in_song(self) -> float:
        return self.start - self.song_start

    @property
    def end_in_song(self) -> float | None:
        return None if self.end is None else self.end - self.song_start


def sung_spans(
    locators: MarkerTrack | Iterable[Marker],
    *,
    end_time: float | None = None,
) -> tuple[SungSpan, ...]:
    """The stretches of a set whose sections are tagged ``#sing``, in order.

    A renderer may want to treat these differently, for example fade the
    picture while the singer is on stage. Boundaries are ``structure_locators``'s:
    a section runs to the next section, song, STOP, AUTOSTOP or SONG END, and
    ignored or unrecognised locators end nothing. ``end_time`` closes a section
    that is still running after the last locator; without it that span's ``end``
    is ``None``.

    The tag on a *song* locator marks nothing and is logged. Taken literally it
    would cover only the stretch before the first section, usually the
    instrumental intro; taken as the whole song it would cover the solos.

    Every notation warning is logged, because a misread locator here is a sung
    section that goes missing. Unverified against a real set.
    """
    markers = list(locators.markers if isinstance(locators, MarkerTrack) else locators)
    # With no end given, end just past the last locator: no locator can sit
    # there, so a section ending there is one that nothing in the set closed.
    provisional_end = math.nextafter(max((m.time for m in markers), default=0.0), math.inf)
    structured = structure_locators(
        markers, end_time=provisional_end if end_time is None else end_time
    )
    for warning in structured.warnings:
        logger.warning("ableset: %s", warning)

    spans: list[SungSpan] = []
    for entry in structured.entries:
        if _has_tag(entry.locator, SING_TAG):
            logger.warning(
                "ableset: %s: #%s on the song %r marks nothing; put it on the sung sections",
                entry.start,
                SING_TAG,
                entry.name,
            )
        for section in entry.sections:
            if not _has_tag(section.locator, SING_TAG):
                continue
            is_open = end_time is None and section.end == provisional_end
            end = None if is_open else section.end
            if spans and spans[-1].end == section.start:
                spans[-1] = replace(spans[-1], end=end, names=(*spans[-1].names, section.name))
            else:
                spans.append(SungSpan(section.start, end, (section.name,), entry.name, entry.start))
    return tuple(spans)


def to_marker_track(structured: StructuredSet) -> MarkerTrack:
    """Produce generic markers for authored content without changing that contract."""
    markers: list[Marker] = []
    for entry in structured.entries:
        markers.append(Marker(entry.start, entry.name))
        markers.extend(Marker(section.start, section.name) for section in entry.sections)
    if any(not marker.label for marker in markers):
        raise ValueError("Generic content markers require nonempty names; inspect Locator warnings")
    return MarkerTrack(tuple(markers), source="<AbleSet notation>")
