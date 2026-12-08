"""Lyric character-tag parsing for dynamic cast switching (issue #6, #33).

Parses a lyrics file containing optional character tags into a sequence of
:class:`~music_video_maker.contracts.LyricLine`. A tag selects the "active"
cast member(s) for itself and every untagged line that follows, until the
next tag switches it again (falling back to the configured default lead
vocalist before any tag has appeared).

Three grammar levels are defined in issue #33 / ``docs/lyrics-format.md``,
and all three are implemented here:

- **Level 1** -- ``[Name]`` or ``[Name: Role]``. One voice audible. Original
  syntax (issue #6), unchanged.
- **Level 2** -- ``[Name & Name]`` or ``[Name & Name: Role]``. Two or more
  voices audible on the same words, in the written order (the first name is
  primary -- see ``LyricLine.character``). Whitespace around ``&`` is
  free-form. The role slot after the colon is accepted syntactically and, as
  with level 1, not otherwise used.
- **Level 3** -- ``[simultaneously] ... [/simultaneously]`` blocks. Two or
  more voices audible on *different* words at the same time.

Level 3 and the one-linear-transcript rule
------------------------------------------
Stage 1 forced alignment maps audio to **one linear text**, and the lyrics
file *is* that text. Counterpoint has two texts over one span, so something
has to give, and the rule (issue #33) is the **alignment spine**: inside a
``[simultaneously]`` block, the **first sub-block is the spine**. Its lines
are ordinary :class:`LyricLine` objects in the returned sequence -- the
transcript stable-ts actually times against. Every later sub-block becomes a
:class:`CounterpointStream`, carried *alongside* the transcript and never in
it, and inherits the spine's span downstream (see
:mod:`music_video_maker.alignment`).

Interleave anchors (issue #129): a line inside a block may end with
``@on <strand> "<word>"`` -- "this line starts on that syllable of that word
in the other strand", e.g. ``while there's time  @on Marcus "con|[fess]|ion"``.
The annotation is split off before anything else reads the line (forced
alignment never sees it, like a tag), validated when the block closes, and
resolved to word positions on :attr:`CounterpointStream.anchors`. One end must
be the spine. Grammar: ``docs/lyrics-format.md``.

Concurrent streams are deliberately **not** paired line by line: in "The
Lucky Ones" the spine block is four lines and the counterpoint is three. Any
pairing rule would be a fiction; the spine's *span* is the only shared fact.

Because the counterpoint text never enters the transcript,
:func:`parse_lyrics_text` returns a :class:`LyricsDocument` -- a plain
``tuple`` of ``LyricLine`` (so every existing caller is unaffected) that
additionally carries ``.counterpoint``. ``alignment.align()`` picks that up
automatically when it is handed a document rather than a bare tuple, so a
level-3 file cannot silently lose its counterpoint by passing through a
caller that predates it.

Every name in a tag -- solo, ``&``-joined, or inside a block -- is validated
against the cast before any ``LyricLine`` is produced from it, so a typo'd
singer fails at config load, before any GPU time is spent.

Tags are always stripped from ``LyricLine.text`` -- forced alignment (issue
#3) must never see a tag, or it pollutes word timestamps. ``LyricLine.raw``
keeps the untouched source line for diagnostics only.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from music_video_maker.contracts import CastMember, LyricLine

logger = logging.getLogger(__name__)

# Matches a leading "[Name]", "[Name: Role]", "[Name & Name]" or
# "[Name & Name: Role]" tag, capturing any trailing text on the same physical
# line (e.g. "[Dianne: Lead] The lucky ones..."). The name group happily
# captures "Jan & Dianne" as one string -- splitting on "&" is done
# separately in _parse_names, once level 3 has been ruled out.
_TAG_RE = re.compile(r"^\[\s*(?P<name>[^\]:]+?)\s*(?::\s*[^\]]*)?\]\s*(?P<rest>.*)$")

# Level 3 (issue #33) block delimiters, matched case-insensitively. They are
# reserved words in the tag namespace: a cast member may not be named either
# of these, and a parser that does not understand them must fail rather than
# read "simultaneously" as a character name.
_BLOCK_OPEN_KEYWORD = "simultaneously"
_BLOCK_CLOSE_KEYWORD = "/simultaneously"
_LEVEL3_ISSUE_URL = "https://github.com/JavaDerek/music-video-pipeline/issues/33"

# Issue #129: an optional trailing interleave anchor on a line inside a
# ``[simultaneously]`` block -- ``while there's time  @on Marcus "con|[fess]|ion"``.
# ``_ANCHOR_TOKEN_RE`` finds the token, ``_ANCHOR_RE`` parses a well-formed
# annotation; a line with the token that does not parse is refused, never read
# as lyrics (forced alignment must not see the annotation as sung words).
_ANCHOR_TOKEN_RE = re.compile(r"(?:^|\s)@on(?:\s|$)")
_ANCHOR_RE = re.compile(
    r"^(?P<lyric>.*?)\s*(?P<source>@on\s+(?P<strand>[^\"]+?)\s+"
    r"\"(?P<word>[^\"]+)\"(?:#(?P<occurrence>\d+))?)\s*$"
)
_ANCHOR_ISSUE_URL = "https://github.com/JavaDerek/music-video-pipeline/issues/129"

# Issue #106: published lyrics abbreviate what was sung -- "(repeat chorus)",
# "Chorus x2", "[Verse 2]" -- and none of those words are ever sung, so none
# can be a correct line of the one linear transcript forced alignment times
# against. A parenthetical is otherwise ordinary line content (the documented
# instrumental markers), so these patterns match only whole-line headers and
# repeat/multiplier forms, never a section word inside a lyric.
_SECTION = (
    r"(?:pre-?\s?chorus|post-?\s?chorus|chorus|verse|refrain|hook|bridge|intro|outro"
    r"|interlude|breakdown|middle\s+eight|coda)"
)
# The sections a parenthetical label means "sing this again" for. "(Intro)",
# "(Bridge)" and "(Outro)" are left alone: they read as instrumental markers.
_SUNG_SECTION = r"(?:pre-?\s?chorus|post-?\s?chorus|chorus|verse|refrain|hook)"
_NUMBER = r"(?:\s*\d+)?"
_MULTIPLIER = r"(?:[x×]\s*\d+|\d+\s*[x×])"
_REPEAT_RES = (
    re.compile(r"^\(.*\b(?:repeat|rpt)\b.*\)$", re.IGNORECASE),
    re.compile(
        rf"^(?:repeat|rpt)(?:\s+(?:{_SECTION}|{_MULTIPLIER}|\d+|all|again|twice))*\s*[:.]?$",
        re.IGNORECASE,
    ),
    re.compile(rf"(?:^|\s)\(?\s*{_MULTIPLIER}\s*\)?$", re.IGNORECASE),
    re.compile(r"\(\s*(?:twice|three\s+times)\s*\)$", re.IGNORECASE),
)
_SECTION_HEADER_RES = (
    re.compile(rf"^{_SECTION}{_NUMBER}\s*(?::.*)?$", re.IGNORECASE),
    re.compile(rf"^\(\s*{_SUNG_SECTION}{_NUMBER}\s*\)$", re.IGNORECASE),
)
_BRACKETED_SECTION_RE = re.compile(rf"^{_SECTION}{_NUMBER}$", re.IGNORECASE)
_DIRECTIVES_ISSUE_URL = "https://github.com/JavaDerek/music-video-pipeline/issues/106"

DRAFT_HEADER_PREFIX = "#!"
"""Marks a header line ``python -m music_video_maker.draft_lyrics`` writes
(issue #105). Every line of the header carries it, and the parser refuses a
file containing *any* such line: deleting them is the operator's explicit "I
have reviewed this", and refusing on one leftover line means a half-deleted
header can never turn into lyrics. A hash of the body would not work as the
gate -- a careful operator who finds nothing to fix never changes it."""


class LyricsError(Exception):
    """Raised when the lyrics source is malformed or references a character
    not in the cast."""


@dataclass(frozen=True)
class InterleaveAnchor:
    """One resolved ``@on`` annotation (issue #129): a point of a counterpoint
    stream that starts at the same instant as a point of the spine.

    Written in the lyrics file as musical structure -- "this line starts on
    the 'fess' of 'confession'" -- never as a clock time (clock times belong
    in ``[[alignment_override]]``). Both sides are resolved at parse time into
    a *word* plus a *syllable fraction* of it, so placement downstream is pure
    arithmetic against the aligned spine:

    * the stream point is word :attr:`stream_word` (0-based over the stream's
      words, in written order), :attr:`stream_syllable` of
      :attr:`stream_syllables` of the way in;
    * the spine point is word :attr:`spine_word` of the spine line
      :attr:`spine_line_index` (``LyricLine`` index space), likewise split.

    An annotation on a spine line pins the spine line's first word (syllable
    0 of 1) to a stream syllable; one on a counterpoint line pins that line's
    first stream word to a spine syllable. Either way the result is the same
    shape, which is why only one placement rule is needed.
    """

    written_on: str
    """``"spine"`` or ``"counterpoint"`` -- which strand's line carried the
    annotation. Diagnostic only; placement does not depend on it."""
    spine_line_index: int
    spine_word: int
    spine_syllable: int
    spine_syllables: int
    stream_word: int
    stream_syllable: int
    stream_syllables: int
    source: str
    """The annotation as written (``@on Marcus "con|[fess]|ion"``), for
    diagnostics. Never fed to forced alignment."""

    @property
    def stream_position(self) -> float:
        """The stream point in fractional word units."""
        return self.stream_word + self.stream_syllable / self.stream_syllables


@dataclass(frozen=True)
class CounterpointStream:
    """One non-spine sub-block of a ``[simultaneously]`` block (issue #33).

    A stream is text sung *at the same time as* the spine, in different
    words. It is deliberately **not** a sequence of :class:`LyricLine`: a
    ``LyricLine`` lives in the transcript index space that Stage 1 aligns and
    that ``LyricCastResolver`` resolves against, and putting concurrent text
    in that space is exactly the index-space confusion this project keeps
    being bitten by. A stream's text is held as plain strings, and the only
    link back to the transcript is :attr:`spine_line_indices`.
    """

    block_index: int
    """Which ``[simultaneously]`` block in the file, 0-based."""
    stream_index: int
    """Position within the block. The spine is 0 (and is *not* represented by
    a ``CounterpointStream`` -- it is in the transcript); counterpoint streams
    are 1, 2, ... in written order."""
    characters: tuple[str, ...]
    """Every character audible on this stream, primary first."""
    texts: tuple[str, ...]
    """The stream's lines, tag-stripped, in written order. Never fed to
    forced alignment."""
    spine_line_indices: tuple[int, ...]
    """``LyricLine.index`` of every spine line this stream is concurrent with.

    This is **LyricLine index space**, not ``AlignedSegment`` index space and
    not a chunk id. The stream's span is derived from these lines' aligned
    timings downstream; the counts need not match (a four-line spine under a
    three-line counterpoint is the real case from "The Lucky Ones")."""
    anchors: tuple[InterleaveAnchor, ...] = ()
    """Interleave anchors tying this stream to the spine (issue #129), in
    stream order. Empty -- the default, and every file written before #129 --
    means the stream is spread proportionally across the spine's span."""

    @property
    def character(self) -> str | None:
        """Primary vocalist of this stream. Mirrors ``LyricLine.character``."""
        return self.characters[0] if self.characters else None

    @property
    def word_count(self) -> int:
        return sum(len(text.split()) for text in self.texts)


class LyricsDocument(tuple):  # noqa: SLOT001 -- tuple subclass on purpose, see docstring
    """The parser's output: a ``tuple`` of :class:`LyricLine` that also carries
    the level-3 counterpoint streams (issue #33).

    A ``tuple`` subclass rather than a new dataclass so that every caller
    written before level 3 -- ``cli.py``, the tests, anything that iterates,
    indexes or ``len()``s the parse result -- keeps working untouched, while
    ``alignment.align()`` can pick ``.counterpoint`` off the same object it
    was already being handed. That property is load-bearing: if counterpoint
    had to travel as a second return value, any caller not yet updated would
    silently drop it and render a file whose counterpoint quietly vanished.

    Note the one sharp edge: slicing (``doc[:3]``) yields a plain ``tuple``
    and therefore drops ``.counterpoint``. That is correct -- a subset of the
    transcript no longer has the spine lines a stream refers to -- but it is
    silent, so slice deliberately.
    """

    # No __slots__: a variable-length built-in subclass cannot have one, so
    # instances carry a __dict__ and the extra state lives there.

    def __new__(
        cls,
        lines: Iterable[LyricLine] = (),
        counterpoint: Iterable[CounterpointStream] = (),
    ) -> LyricsDocument:
        self = super().__new__(cls, lines)
        self._counterpoint = tuple(counterpoint)
        return self

    def __reduce__(self):  # noqa: D105 -- copy/pickle must keep the streams
        # Without this, copy/deepcopy/pickle rebuild a tuple subclass from its
        # items alone and the counterpoint would vanish silently -- the exact
        # failure mode this class exists to prevent.
        return (self.__class__, (tuple(self), self._counterpoint))

    @property
    def counterpoint(self) -> tuple[CounterpointStream, ...]:
        """Every non-spine stream in the file, in file order. Empty for a
        level-1/level-2 file, which is every file written before #33."""
        return self._counterpoint

    @property
    def lines(self) -> tuple[LyricLine, ...]:
        """The transcript itself, as a plain tuple."""
        return tuple(self)

    @property
    def has_counterpoint(self) -> bool:
        return bool(self._counterpoint)

    def counterpoint_for_line(self, line_index: int) -> tuple[CounterpointStream, ...]:
        """Every stream sung concurrently with the spine line ``line_index``.

        ``line_index`` is ``LyricLine.index`` -- transcript index space. The
        lookup exists so a downstream stage asking "is anyone else singing
        here?" does not have to re-derive the answer by scanning
        ``spine_line_indices`` itself and get the index space wrong.
        """
        return tuple(
            stream for stream in self._counterpoint if line_index in stream.spine_line_indices
        )


def parse_lyrics(
    lyrics_file: Path | str,
    cast: Mapping[str, CastMember],
    default_lead_vocalist: str,
) -> LyricsDocument:
    """Parse a lyrics file on disk into tag-stripped, character-resolved lines.

    ``cast`` and ``default_lead_vocalist`` are passed explicitly rather than a
    full ``RunConfig`` so this stays independently testable and reusable.
    """
    path = Path(lyrics_file)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        logger.exception("Failed to read lyrics file: %s", path)
        raise
    return parse_lyrics_text(text, cast, default_lead_vocalist)


def parse_lyrics_text(
    text: str,
    cast: Mapping[str, CastMember],
    default_lead_vocalist: str,
) -> LyricsDocument:
    """Parse raw lyrics text into tag-stripped, character-resolved lines.

    Blank lines are skipped entirely (they neither switch the active
    character nor produce a :class:`LyricLine`). Every other non-blank line
    becomes exactly one ``LyricLine`` -- including bracketed instrumental
    markers such as ``(guitar solo)``, which forced alignment (issue #3) is
    expected to time against instrumental audio rather than vocals.

    Level 3 (issue #33): lines inside a ``[simultaneously]`` block belong to
    the block's *first* sub-block (the alignment spine) and are emitted as
    ordinary ``LyricLine`` objects in the normal index space; every later
    sub-block is returned as a :class:`CounterpointStream` on the
    :class:`LyricsDocument`, never as transcript text.
    """
    state = _ParseState(cast=dict(cast), default_lead_vocalist=default_lead_vocalist)

    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        _refuse_draft_header(stripped, line_number)
        lyric, anchor = _split_anchor(stripped, line_number, cast)
        _refuse_directive(lyric, line_number, cast)
        state.feed(lyric, raw=stripped, anchor=anchor)

    state.finish()

    characters_used = sorted(
        {name for line in state.lines for name in line.characters}
        | {name for stream in state.streams for name in stream.characters}
    )
    logger.info(
        "Parsed %d lyric line(s); %d counterpoint stream(s) across %d "
        "[simultaneously] block(s); characters used: %s",
        len(state.lines),
        len(state.streams),
        state.blocks_seen,
        characters_used,
    )
    return LyricsDocument(state.lines, state.streams)


class _SubBlock:
    """One ``[Name]``-tagged sub-block inside a ``[simultaneously]`` block."""

    def __init__(self, characters: tuple[str, ...]) -> None:
        self.characters = characters
        self.texts: list[str] = []
        self.line_indices: list[int] = []
        # Every line's words, for spine and counterpoint alike, so an anchor
        # in one strand can find its word in another (issue #129).
        self.line_words: list[list[str]] = []
        self.anchors: list[tuple[int, _PendingAnchor]] = []
        """(line position within this sub-block, the annotation on it)."""


class _ParseState:
    """The line-at-a-time parser, with just enough state for level-3 blocks.

    Split out of :func:`parse_lyrics_text` so the flat (level 1/2) path and
    the block path can be read independently instead of as one nested loop.
    """

    def __init__(self, cast: Mapping[str, CastMember], default_lead_vocalist: str) -> None:
        self._cast = cast
        self._default_lead_vocalist = default_lead_vocalist
        self.lines: list[LyricLine] = []
        self.streams: list[CounterpointStream] = []
        self.blocks_seen = 0
        self._index = 0
        self._active_characters: tuple[str, ...] = ()

        # Level-3 block state. ``_block_subs`` is None when not inside a block.
        self._block_subs: list[_SubBlock] | None = None
        self._block_index = 0
        self._characters_before_block: tuple[str, ...] = ()

    # -- driving ---------------------------------------------------------- #

    def feed(
        self, stripped: str, *, raw: str | None = None, anchor: _PendingAnchor | None = None
    ) -> None:
        raw = stripped if raw is None else raw
        if anchor is not None:
            if self._block_subs is None:
                self._fail(
                    f"line {anchor.line_number}: an '@on' interleave anchor "
                    f"({anchor.source!r}) is only meaningful inside a "
                    f"'[{_BLOCK_OPEN_KEYWORD}]' block, where there is another strand to "
                    f"anchor to (see {_ANCHOR_ISSUE_URL})"
                )
            if _TAG_RE.match(stripped):
                self._fail(
                    f"line {anchor.line_number}: an '@on' interleave anchor "
                    f"({anchor.source!r}) goes at the end of a lyric line, not on a tag"
                )
            self._block_content(stripped, raw=raw, anchor=anchor)
            return
        match = _TAG_RE.match(stripped)
        if match:
            name_field = match.group("name").strip()
            rest = match.group("rest").strip()
            keyword = name_field.lower()
            if keyword == _BLOCK_OPEN_KEYWORD:
                self._open_block(rest)
                return
            if keyword == _BLOCK_CLOSE_KEYWORD:
                self._close_block(rest)
                return
            self._tag(name_field, rest, raw)
            return
        self._content(stripped, raw=raw)

    def finish(self) -> None:
        if self._block_subs is not None:
            self._fail(
                f"unclosed '[{_BLOCK_OPEN_KEYWORD}]' block: the file ends without a "
                f"'[{_BLOCK_CLOSE_KEYWORD}]' -- every block must be closed explicitly "
                f"(see {_LEVEL3_ISSUE_URL})"
            )

    # -- level 1/2 -------------------------------------------------------- #

    def _tag(self, name_field: str, rest: str, raw: str) -> None:
        names = _parse_names(name_field)
        for name in names:
            _validate_character(name, self._cast)

        if self._block_subs is not None:
            # Inside a block, a tag opens a new sub-block rather than
            # switching the active character of the transcript.
            if rest:
                self._fail(
                    f"character tag '[{name_field}]' inside a '[{_BLOCK_OPEN_KEYWORD}]' "
                    "block must be on its own line, with its lyric lines beneath it"
                )
            self._block_subs.append(_SubBlock(names))
            return

        self._active_characters = names
        if rest:
            self._emit(rest, names, raw, authored=True)

    def _content(self, stripped: str, *, raw: str) -> None:
        if self._block_subs is not None:
            self._block_content(stripped, raw=raw)
            return
        # Issue #101: whether a tag is in force is recorded, not inferred
        # later. ``_active_characters`` empty means nobody has tagged this
        # part of the file, so the names below are the configured default
        # lead -- a fallback, not an authored fact, even though the resulting
        # tuple looks identical to an explicit ``[Dianne]``.
        authored = bool(self._active_characters)
        characters = (
            self._active_characters
            if self._active_characters
            else (self._default_lead_vocalist,)
        )
        for name in characters:
            _validate_character(name, self._cast)
        self._emit(stripped, characters, raw, authored=authored)

    def _emit(
        self, content: str, characters: tuple[str, ...], raw: str, *, authored: bool
    ) -> int:
        line_index = self._index
        self.lines.append(
            LyricLine(
                index=line_index,
                text=content,
                characters=characters,
                characters_authored=authored,
                raw=raw,
            )
        )
        self._index += 1
        return line_index

    # -- level 3 ---------------------------------------------------------- #

    def _open_block(self, rest: str) -> None:
        if self._block_subs is not None:
            self._fail(
                f"'[{_BLOCK_OPEN_KEYWORD}]' blocks cannot nest -- close the open block "
                f"with '[{_BLOCK_CLOSE_KEYWORD}]' first"
            )
        if rest:
            self._fail(
                f"'[{_BLOCK_OPEN_KEYWORD}]' must be on its own line; found content after "
                f"it ({rest!r})"
            )
        self._characters_before_block = self._active_characters
        self._block_subs = []

    def _block_content(
        self, stripped: str, *, raw: str, anchor: _PendingAnchor | None = None
    ) -> None:
        assert self._block_subs is not None
        if not self._block_subs:
            self._fail(
                f"a '[{_BLOCK_OPEN_KEYWORD}]' block must open with a character tag; "
                f"found the line {stripped!r} before any '[Name]' tag"
            )
        sub = self._block_subs[-1]
        if len(self._block_subs) == 1:
            # First sub-block == the alignment spine: it *is* the transcript
            # for this span, so it goes into the ordinary line index space.
            # A sub-block's names come from its own ``[Name]`` tag, which is
            # as authored as a flat tag (issue #101).
            sub.line_indices.append(
                self._emit(stripped, sub.characters, raw, authored=True)
            )
        else:
            sub.texts.append(stripped)
        if anchor is not None:
            sub.anchors.append((len(sub.line_words), anchor))
        sub.line_words.append(stripped.split())

    def _close_block(self, rest: str) -> None:
        if self._block_subs is None:
            self._fail(
                f"'[{_BLOCK_CLOSE_KEYWORD}]' without a matching '[{_BLOCK_OPEN_KEYWORD}]'"
            )
        if rest:
            self._fail(
                f"'[{_BLOCK_CLOSE_KEYWORD}]' must be on its own line; found content after "
                f"it ({rest!r})"
            )
        subs = self._block_subs
        assert subs is not None
        if len(subs) < 2:
            self._fail(
                f"a '[{_BLOCK_OPEN_KEYWORD}]' block needs at least two voices singing "
                f"different words (found {len(subs)}); for one voice, use a plain "
                "'[Name]' tag instead"
            )
        spine = subs[0]
        for stream_index, sub in enumerate(subs):
            content = sub.line_indices if stream_index == 0 else sub.texts
            if not content:
                self._fail(
                    f"sub-block '[{' & '.join(sub.characters)}]' inside a "
                    f"'[{_BLOCK_OPEN_KEYWORD}]' block has no lyric lines"
                )
        anchors_by_stream = self._resolve_anchors(subs)
        for stream_index, sub in enumerate(subs[1:], start=1):
            self.streams.append(
                CounterpointStream(
                    block_index=self._block_index,
                    stream_index=stream_index,
                    characters=sub.characters,
                    texts=tuple(sub.texts),
                    spine_line_indices=tuple(spine.line_indices),
                    anchors=tuple(
                        sorted(
                            anchors_by_stream.get(stream_index, ()),
                            key=lambda a: a.stream_position,
                        )
                    ),
                )
            )

        self._block_index += 1
        self.blocks_seen += 1
        self._block_subs = None
        # A block has no single "last voice", so inheriting one of the
        # concurrent voices would silently privilege one of them. The tag in
        # force before the block is restored instead; anything else should be
        # tagged explicitly after the block.
        self._active_characters = self._characters_before_block

    def _resolve_anchors(self, subs: list[_SubBlock]) -> dict[int, list[InterleaveAnchor]]:
        """Resolve every ``@on`` in a closed block to word positions (#129).

        Done at the close, not line by line, because a spine line is written
        *before* the counterpoint word it anchors to. Every failure names the
        line and the annotation, at parse time.
        """
        spine = subs[0]
        resolved: dict[int, list[InterleaveAnchor]] = {}
        for own_index, sub in enumerate(subs):
            for line_pos, pending in sub.anchors:
                target_index = self._anchor_target(subs, own_index, pending)
                target = subs[target_index]
                word_index, syllable, syllables = self._anchor_word(target, pending)
                if own_index == 0:
                    stream_index = target_index
                    anchor = InterleaveAnchor(
                        written_on="spine",
                        spine_line_index=spine.line_indices[line_pos],
                        spine_word=0,
                        spine_syllable=0,
                        spine_syllables=1,
                        stream_word=word_index,
                        stream_syllable=syllable,
                        stream_syllables=syllables,
                        source=pending.source,
                    )
                else:
                    stream_index = own_index
                    spine_line, spine_word = _line_and_offset(spine.line_words, word_index)
                    anchor = InterleaveAnchor(
                        written_on="counterpoint",
                        spine_line_index=spine.line_indices[spine_line],
                        spine_word=spine_word,
                        spine_syllable=syllable,
                        spine_syllables=syllables,
                        stream_word=sum(len(words) for words in sub.line_words[:line_pos]),
                        stream_syllable=0,
                        stream_syllables=1,
                        source=pending.source,
                    )
                resolved.setdefault(stream_index, []).append(anchor)
        return resolved

    def _anchor_target(
        self, subs: list[_SubBlock], own_index: int, pending: _PendingAnchor
    ) -> int:
        wanted = frozenset(pending.names)
        matches = [i for i, sub in enumerate(subs) if frozenset(sub.characters) == wanted]
        label = " & ".join(pending.names)
        where = f"line {pending.line_number}: interleave anchor {pending.source!r}"
        if not matches:
            strands = ", ".join(f"[{' & '.join(sub.characters)}]" for sub in subs)
            self._fail(
                f"{where} names [{label}], which is not a strand in this "
                f"'[{_BLOCK_OPEN_KEYWORD}]' block (its strands are {strands}); name another "
                "sub-block by the names in its tag"
            )
        if len(matches) > 1:
            self._fail(
                f"{where} is ambiguous: {len(matches)} sub-blocks in this block are tagged "
                f"[{label}]"
            )
        target = matches[0]
        if target == own_index:
            self._fail(
                f"{where} names its own strand [{label}]; an anchor ties a line to a "
                "word in another strand of the same block"
            )
        if own_index != 0 and target != 0:
            self._fail(
                f"{where} ties two counterpoint strands to each other; an anchor must "
                "connect a counterpoint strand with the spine (the block's first "
                "sub-block), because only the spine's timing is measured"
            )
        return target

    def _anchor_word(self, target: _SubBlock, pending: _PendingAnchor) -> tuple[int, int, int]:
        """``(flat word index in target, syllable, syllable count)``."""
        wanted = _normalise_word(pending.word)
        positions = [
            i
            for i, word in enumerate(w for words in target.line_words for w in words)
            if _normalise_word(word) == wanted
        ]
        where = f"line {pending.line_number}: interleave anchor {pending.source!r}"
        label = " & ".join(target.characters)
        if not positions:
            self._fail(
                f"{where}: the word {pending.word!r} does not occur in the [{label}] strand "
                "of this block (matching ignores case and punctuation; the syllables "
                "between '|' must spell the word)"
            )
        if pending.occurrence is None:
            if len(positions) > 1:
                choices = ", ".join(
                    f'"{pending.written_word}"#{n}' for n in range(1, len(positions) + 1)
                )
                self._fail(
                    f"{where}: {pending.word!r} occurs {len(positions)} times in the "
                    f"[{label}] strand; say which occurrence ({choices})"
                )
            return positions[0], pending.syllable, pending.syllables
        if not 1 <= pending.occurrence <= len(positions):
            self._fail(
                f"{where}: asks for occurrence #{pending.occurrence} of {pending.word!r}, "
                f"but the [{label}] strand has {len(positions)}"
            )
        return positions[pending.occurrence - 1], pending.syllable, pending.syllables

    def _fail(self, message: str) -> None:
        logger.error("Malformed lyrics file: %s", message)
        raise LyricsError(message)


@dataclass(frozen=True)
class _PendingAnchor:
    """An ``@on`` annotation as written, before its block is closed."""

    names: tuple[str, ...]
    word: str
    """The syllables joined, brackets removed: what is matched."""
    written_word: str
    """The quoted text exactly as written, ``con|[fess]|ion``."""
    syllable: int
    syllables: int
    occurrence: int | None
    source: str
    line_number: int


def _normalise_word(word: str) -> str:
    return re.sub(r"[^\w']", "", word.lower()).strip("'")


def _line_and_offset(line_words: Sequence[Sequence[str]], flat_index: int) -> tuple[int, int]:
    for line_pos, words in enumerate(line_words):
        if flat_index < len(words):
            return line_pos, flat_index
        flat_index -= len(words)
    raise IndexError(flat_index)  # pragma: no cover -- positions come from line_words


def _split_anchor(
    stripped: str, line_number: int, cast: Mapping[str, CastMember]
) -> tuple[str, _PendingAnchor | None]:
    """Split a trailing ``@on`` interleave anchor off a line (issue #129).

    Syntax only: whether the named strand and word exist is checked when the
    enclosing block closes. Returns the line unchanged and ``None`` when it
    carries no anchor.
    """
    if not _ANCHOR_TOKEN_RE.search(stripped):
        return stripped, None

    def refuse(problem: str) -> None:
        message = (
            f"line {line_number}: {problem} -- the form is "
            '`<lyric>  @on <Name> "<word>"`, with one syllable marked as in '
            f'"con|[fess]|ion" and an optional #N occurrence (see {_ANCHOR_ISSUE_URL})'
        )
        logger.error("Malformed lyrics file: %s", message)
        raise LyricsError(message)

    match = _ANCHOR_RE.match(stripped)
    if match is None:
        refuse(f"malformed '@on' interleave anchor in {stripped!r}")
    assert match is not None
    lyric = match.group("lyric").strip()
    source = match.group("source")
    if not lyric:
        refuse(f"the '@on' interleave anchor {source!r} has no lyric before it")
    names = _parse_names(match.group("strand").strip())
    for name in names:
        _validate_character(name, cast)

    written = match.group("word").strip()
    parts = written.split("|")
    marked = [i for i, part in enumerate(parts) if part.startswith("[") and part.endswith("]")]
    syllables = [part[1:-1] if i in marked else part for i, part in enumerate(parts)]
    if any(not syl or "[" in syl or "]" in syl for syl in syllables):
        refuse(f"malformed syllables {written!r} in {source!r}")
    if len(marked) > 1:
        refuse(f"{source!r} marks {len(marked)} syllables; mark exactly one with [ ]")
    if len(parts) > 1 and not marked:
        refuse(
            f"{source!r} splits the word into syllables but does not mark which one the "
            "line starts on; put [ ] around it"
        )
    occurrence = match.group("occurrence")
    if occurrence is not None and int(occurrence) < 1:
        refuse(f"occurrence #{occurrence} in {source!r} must be 1 or more")
    return lyric, _PendingAnchor(
        names=names,
        word="".join(syllables),
        written_word=written,
        syllable=marked[0] if marked else 0,
        syllables=len(parts),
        occurrence=int(occurrence) if occurrence is not None else None,
        source=source,
        line_number=line_number,
    )


def _refuse_draft_header(stripped: str, line_number: int) -> None:
    """Refuse an unreviewed ``--draft-lyrics`` draft (issue #105). ASR may
    draft the lyrics file; its output never reaches Stage 1 directly."""
    if not stripped.startswith(DRAFT_HEADER_PREFIX):
        return
    message = (
        f"line {line_number}: this lyrics file is still an unreviewed --draft-lyrics draft "
        f"(it has a {DRAFT_HEADER_PREFIX!r} header line). Listen through it against the "
        "vocal stem, correct it -- its .report.txt lists where to listen -- then delete "
        f"every line starting {DRAFT_HEADER_PREFIX!r}; that deletion is what accepts it"
    )
    logger.error("Malformed lyrics file: %s", message)
    raise LyricsError(message)


def _refuse_directive(stripped: str, line_number: int, cast: Mapping[str, CastMember]) -> None:
    """Refuse a repeat or section directive before it can reach the transcript (#106).

    A bracketed line is a character tag first: ``[Hook]`` is refused only
    when no cast member is called ``Hook``. Checked before the tag parser so a
    ``[Chorus]`` header is reported as a header rather than as an unknown
    character, which sent the operator to the wrong file.
    """
    tag = _TAG_RE.match(stripped)
    if tag:
        candidate = tag.group("name").strip()
        if candidate in cast:
            return
        header_res: tuple[re.Pattern[str], ...] = (_BRACKETED_SECTION_RE,)
    else:
        candidate = stripped
        header_res = _SECTION_HEADER_RES

    if any(pattern.search(candidate) for pattern in _REPEAT_RES):
        message = (
            f"line {line_number}: {stripped!r} is a repeat directive, not sung words; "
            "forced alignment would time it as lyrics. Write the repeated lines out "
            f"as sung, once for every time they are sung (see {_DIRECTIVES_ISSUE_URL})"
        )
    elif any(pattern.search(candidate) for pattern in header_res):
        message = (
            f"line {line_number}: {stripped!r} is a section header, not sung words; "
            "forced alignment would time it as lyrics. Delete it -- the lyrics file "
            f"is only what is sung, in the order it is sung (see {_DIRECTIVES_ISSUE_URL})"
        )
    else:
        return
    logger.error("Malformed lyrics file: %s", message)
    raise LyricsError(message)


def _parse_names(name_field: str) -> tuple[str, ...]:
    """Split a tag's name field on ``&`` into one or more character names.

    A bare ``[Name]`` (no ``&``) yields a single-element tuple, so level 1
    tags are handled by exactly the same code path as level 2 -- there is no
    separate "solo" branch to keep in sync. Whitespace around ``&`` is
    free-form (issue #33): ``"A&B"``, ``"A & B"`` and ``"A   &   B"`` are
    equivalent.
    """
    names = tuple(part.strip() for part in name_field.split("&"))
    if not names or any(not name for name in names):
        logger.error("Malformed character tag %r: empty name around '&'", name_field)
        raise LyricsError(f"malformed character tag {name_field!r}: empty name around '&'")
    return names


def _validate_character(name: str, cast: Mapping[str, CastMember]) -> None:
    if name not in cast:
        known = sorted(cast)
        logger.error("Unknown character %r referenced in lyrics (known cast: %s)", name, known)
        raise LyricsError(
            f"unknown character {name!r} in lyrics; known cast members: {known}"
        )


class LyricCastResolver:
    """Concrete :class:`music_video_maker.contracts.CastResolver` (issue #6).

    Resolves the :class:`CastMember` active for a given ``LyricLine.index``.
    Downstream stages carry that same ``index`` through to
    :class:`~music_video_maker.contracts.AlignedSegment` (issue #3), so this
    resolver is the seam Stage 2 prompt expansion (issue #5) uses to fetch the
    right reference image per segment.
    """

    def __init__(self, lines: Sequence[LyricLine], cast: Mapping[str, CastMember]) -> None:
        self._character_by_index: dict[int, str | None] = {
            line.index: line.character for line in lines
        }
        self._cast = dict(cast)

    def resolve(self, line_index: int) -> CastMember:
        if line_index not in self._character_by_index:
            logger.error("No parsed lyric line with index=%d to resolve cast for", line_index)
            raise LyricsError(f"no lyric line with index {line_index}")

        character = self._character_by_index[line_index]
        if character is None or character not in self._cast:
            known = sorted(self._cast)
            logger.error(
                "Line index=%d resolved to character %r, not in cast (known: %s)",
                line_index,
                character,
                known,
            )
            raise LyricsError(f"character {character!r} not found in cast: {known}")

        return self._cast[character]
