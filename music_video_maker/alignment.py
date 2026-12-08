"""Stage 1: forced alignment of the master audio to lyric text (issue #3).

Uses ``stable-ts`` **forced alignment** (``model.align()``) -- never
``model.transcribe()``. The lyrics file is immutable truth (see project
CLAUDE.md); ASR transcription of sung vocals buried in an instrumental mix
hallucinates words that were never sung. ``suppress_silence=True`` clamps
timestamps to detected silence instead of stretching a word across a guitar
solo, and ``regroup=True`` lets stable-ts restructure the forced words into
logical segments.

**Correction (issue #96, read from the stable-ts 2.19.1 source, not from
memory):** this docstring used to say ``suppress_silence=True`` "enables
stable-ts's integrated Silero VAD". It does not. In
``stable_whisper/options.py`` the ``vad`` option defaults to ``False``, and
``stabilization/__init__.py`` branches on it: ``predict_with_vad`` runs Silero,
``predict_with_nonvad`` runs ``wav2mask`` -- a **volume-quantization** mask
(``q_levels=20``, ``k_size=5``) that marks quiet audio as silent. So what this
call has always used is a loudness threshold, not a speech detector. That
matters for exactly the failure #96 documents: a guitar note is not quiet, so
nothing in the silence mask can suppress a lyric placed on top of one. The
levers that would -- ``vad=True`` (+ ``vad_threshold``, default 0.35),
``only_voice_freq=True`` (200-5000Hz), ``denoiser="demucs"``, and
``failure_threshold`` -- are inventoried in ``docs/voicing-corpus.md`` with the
one-command experiment for each. None is enabled here: every one of them
re-cuts the timeline for every song, which re-anchors every authored shot plan,
and that is a decision to take on measured evidence rather than a correction.

``stable-ts`` (and the ``torch`` it depends on) is an optional, heavy
``[align]`` extra -- it must never be imported at module load time, or every
other lane's tests (which do not install it) break. It is imported lazily,
inside :func:`_load_model`, only when no model is injected.

Counterpoint (issue #33, level 3): ``model.align()`` maps audio to **one
linear text**, so a section where two voices sing *different* words at once
cannot be handed to it as two streams. The **alignment spine rule** resolves
that: the spine (the first sub-block of a ``[simultaneously]`` block) is the
only text stable-ts ever sees, and each concurrent
:class:`~music_video_maker.lyrics.CounterpointStream` *inherits that span*,
its words distributed proportionally across it (issue #33 open question 2 --
proportional, because no lip-sync accuracy claim can be made about a voice
the aligner never heard separately) -- or, when the lyrics carry interleave
anchors (issue #129), placed piecewise between anchors pinned to the aligned
spine; still derived, and each segment records which. Those derived segments
come back as
:class:`ConcurrentSegment` on a :class:`CounterpointAlignmentResult`, which
**is** an ``AlignmentResult`` -- every stage written before #33 keeps seeing
exactly the spine timeline it always did, and a stage that understands
counterpoint reads the extra tuple.

Alignment quality (issue #35): every call to :func:`align` routes stable-ts's
own ``warnings`` (e.g. ``"1/27 segments failed to align."``) into ``logger``,
runs :func:`music_video_maker.alignment_quality.evaluate_alignment_quality`
over the result, and logs its summary at INFO unconditionally. Pass
``strict_alignment=True`` to additionally raise
:class:`music_video_maker.alignment_quality.AlignmentQualityError` when the
report has a critical finding -- see ``alignment_quality``'s module
docstring for the full API and the checks it runs.
"""

from __future__ import annotations

import logging
import warnings
import wave
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from music_video_maker import alignment_quality, spine_onsets, transcript_witness
from music_video_maker.contracts import (
    AlignedSegment,
    AlignmentOverride,
    AlignmentResult,
    LyricLine,
    WordTiming,
)
from music_video_maker.lyrics import CounterpointStream

logger = logging.getLogger(__name__)

_WordPositions = tuple[tuple[int, int], ...]
"""Per aligned segment: ``(word offset in the segment, lyric word position)``
pairs -- which lyric word(s) each aligned word times (issue #130). An aligned
word can time more than one position, and a position more than one word."""

DEFAULT_MODEL_SIZE = "base"
DEFAULT_LANGUAGE = "en"

COUNTERPOINT_PLACEMENTS = ("proportional", "call-and-response")
"""How a counterpoint stream *without* ``@on`` anchors is placed (issue #129).
``proportional`` (the default, issue #33) spreads its words evenly across the
spine's span. ``call-and-response`` is for a section where the second voice
sings in the gaps of the spine: each of its lines starts on the held last word
of a spine line and ends just past the start of the next spine phrase."""

CALL_RESPONSE_OVERLAP_SECONDS = 0.5
"""How far past the next spine phrase's start a call-and-response line runs: the
response is still sounding when the call begins again. Measured as a constant
0.50 s on the one real duet this was reconstructed from; one song is the whole
of the evidence, so it is a named constant, not a config key."""


@dataclass(frozen=True)
class ConcurrentSegment(AlignedSegment):
    """A counterpoint segment (issue #33): words sung *at the same time* as
    the spine, whose timings are **derived** from the spine's span rather
    than measured against the audio.

    A subclass of :class:`AlignedSegment` so anything that can read a segment
    can read one of these, with three extra facts a consumer needs in order
    not to confuse index spaces:

    * :attr:`index` continues the spine's numbering rather than restarting at
      0, so a bare segment index identifies exactly one segment across both
      tuples. It is still ``AlignedSegment`` index space -- never a
      ``LyricLine`` index and never a chunk id.
    * :attr:`spine_segment_indices` names the spine segments this one
      overlaps in time, which is how Stage 2a can tell that a chunk built
      from spine segment *n* also has another voice in it.
    * :attr:`stream_index` / :attr:`block_index` identify which concurrent
      voice of which ``[simultaneously]`` block produced it.

    Deliberately *not* in ``result.segments``: those are the spine, and the
    spine alone is the timeline the video is cut against. Merging the two
    tuples would double-count ``voiced_duration`` and make every concurrent
    segment look like an overlapping-segments defect.
    """

    spine_segment_indices: tuple[int, ...] = ()
    stream_index: int = 0
    """Which concurrent voice within its block. 1-based: 0 is the spine,
    which is never a ``ConcurrentSegment``."""
    block_index: int = 0
    """Which ``[simultaneously]`` block in the lyrics file, 0-based."""
    placement: str = "proportional"
    """How this segment's times were derived (issue #129). ``"proportional"``:
    the stream's words spread evenly across the spine's span (#33).
    ``"anchored"``: placed piecewise between interleave anchors pinned to the
    aligned spine. Either way **derived, not measured** -- a review surface
    should say which, and how many anchors (:attr:`anchor_count`) it rests on."""
    anchor_count: int = 0
    """Interleave anchors the placement actually used (``0`` when
    proportional). Anchors that could not be honoured are not counted."""


@dataclass(frozen=True)
class CounterpointAlignmentResult(AlignmentResult):
    """An :class:`AlignmentResult` that also carries the concurrent voices.

    Returned by :func:`align` only when the lyrics actually contain
    counterpoint, so a level-1/level-2 file keeps getting a plain
    ``AlignmentResult`` and nothing about the common path changes.

    ``voiced_duration`` deliberately still counts the spine only:
    counterpoint occupies *the same seconds* of the master track, and adding
    them would report more vocal than the track contains.
    """

    concurrent_segments: tuple[ConcurrentSegment, ...] = ()

    @property
    def all_segments(self) -> tuple[AlignedSegment, ...]:
        """Spine + concurrent, in segment-index order. For reporting and
        diagnostics -- not a timeline."""
        return tuple(sorted(self.segments + self.concurrent_segments, key=lambda s: s.index))

    def concurrent_for_segment(self, segment_index: int) -> tuple[ConcurrentSegment, ...]:
        """Concurrent segments overlapping the spine segment ``segment_index``.

        ``segment_index`` is spine ``AlignedSegment`` index space. Provided so
        Stage 2a can ask "does this chunk have another voice in it?" without
        re-deriving overlap and getting the index space wrong -- the recurring
        bug this project keeps paying for.
        """
        return tuple(
            segment
            for segment in self.concurrent_segments
            if segment_index in segment.spine_segment_indices
        )

    def concurrent_in_span(self, start: float, end: float) -> tuple[ConcurrentSegment, ...]:
        """Concurrent segments overlapping the time span ``[start, end)``.

        The timeline-space companion to :meth:`concurrent_for_segment`, for a
        consumer (Stage 2a merges/splits chunks) that holds seconds rather
        than segment indices.
        """
        return tuple(
            segment
            for segment in self.concurrent_segments
            if segment.start < end and segment.end > start
        )


class AlignmentOverrideError(ValueError):
    """An authored :class:`~music_video_maker.contracts.AlignmentOverride`
    cannot be applied: unknown segment index, inverted span, or a span that
    would overlap a neighboring segment. Always a refusal -- a stale override
    (the lyrics changed, the indices moved) silently retiming the wrong
    segment is exactly the failure class the mandatory ``reason`` exists to
    make debuggable, not survivable."""


def _apply_overrides(
    segments: tuple[AlignedSegment, ...],
    overrides: Sequence[AlignmentOverride],
) -> tuple[AlignedSegment, ...]:
    """Retime the named segments, refusing anything incoherent. See
    :class:`~music_video_maker.contracts.AlignmentOverride`.

    All overrides are applied first and the FINAL sequence is validated for
    chronology -- not each step against not-yet-moved neighbors. Two
    overrides that are only coherent together (moving adjacent segments
    later in tandem) must not depend on the order they were written in the
    config file.
    """
    result = list(segments)
    for override in overrides:
        if not (0 <= override.segment_index < len(result)):
            raise AlignmentOverrideError(
                f"alignment override names segment {override.segment_index} but only "
                f"{len(result)} segment(s) were aligned (reason given: {override.reason!r})"
            )
        if override.end <= override.start:
            raise AlignmentOverrideError(
                f"alignment override for segment {override.segment_index} has an inverted "
                f"span {override.start!r}..{override.end!r} (reason: {override.reason!r})"
            )
        idx = override.segment_index
        old = result[idx]
        words = old.words
        if words:
            per = (override.end - override.start) / len(words)
            words = tuple(
                replace(w, start=override.start + i * per, end=override.start + (i + 1) * per)
                for i, w in enumerate(words)
            )
        result[idx] = replace(old, start=override.start, end=override.end, words=words)
        logger.warning(
            "Alignment override applied: segment %d [%.3f-%.3f] -> [%.3f-%.3f] (%r). "
            "Reason: %s",
            idx,
            old.start,
            old.end,
            override.start,
            override.end,
            old.text[:48],
            override.reason,
        )

    overridden = {o.segment_index for o in overrides}
    # strict=False deliberately: this is the adjacent-pairs idiom, so the two
    # operands differ in length by one *by construction*. strict=True would
    # raise on every well-formed timeline.
    for a, b in zip(result, result[1:], strict=False):
        if a.end > b.start + 1e-6:
            blame = [i for i in (a.index, b.index) if i in overridden]
            raise AlignmentOverrideError(
                f"after applying alignment overrides, segment {a.index} "
                f"(ends {a.end:.3f}) overlaps segment {b.index} (starts {b.start:.3f}). "
                f"Override(s) on segment(s) {blame or 'none -- pre-existing overlap?'} "
                f"retime against a timeline they disagree with; fix the neighboring "
                f"spans too"
            )
    return tuple(result)


def align(
    audio_file: Path | str,
    lyric_lines: Sequence[LyricLine],
    *,
    model: object | None = None,
    model_size: str = DEFAULT_MODEL_SIZE,
    language: str = DEFAULT_LANGUAGE,
    strict_alignment: bool = False,
    counterpoint: Sequence[CounterpointStream] | None = None,
    overrides: Sequence[AlignmentOverride] = (),
    on_quality_report: Callable[[alignment_quality.AlignmentQualityReport], None] | None = None,
    transcript_file: Path | str | None = None,
    counterpoint_placement: str = "proportional",
    refine_spine_onsets: bool = False,
    loudness_reader: spine_onsets.LoudnessReader | None = None,
) -> AlignmentResult:
    """Force-align ``audio_file`` against tag-stripped ``lyric_lines``.

    ``lyric_lines`` must already be tag-stripped (issue #6's output) -- this
    function never parses ``[Name: Role]`` tags itself, it only carries each
    line's already-resolved ``character`` through onto the output segments.

    ``model`` is the injectable stable-ts model seam: tests pass a fake/mock
    exposing ``.align(audio, text, language=..., suppress_silence=...,
    regroup=...)`` shaped like stable-ts's ``WhisperResult``. When ``model``
    is ``None``, a real model is lazily loaded via stable-ts (requires the
    ``[align]`` extra -- not available/needed in the test environment).

    ``strict_alignment`` (issue #35, mirrors ``RunConfig.strict_alignment``
    -- callers such as cli.py pass their config value straight through) --
    when ``True``, raises ``alignment_quality.AlignmentQualityError`` if the
    computed quality report has a critical finding. Default ``False``
    matches the existing behaviour: report, never refuse. The quality
    summary is logged at INFO either way, on every call.

    ``counterpoint`` (issue #33 level 3) is the sequence of concurrent
    streams whose spine is in ``lyric_lines``. Leave it ``None`` and it is
    read off ``lyric_lines`` itself when that is a
    :class:`~music_video_maker.lyrics.LyricsDocument` -- which is what
    ``parse_lyrics`` returns, so an unmodified caller cannot silently drop a
    file's counterpoint. Pass it explicitly (including ``()`` to suppress)
    when the lines and the streams are held separately. With any stream
    present the return value is a :class:`CounterpointAlignmentResult` (with
    an empty ``concurrent_segments`` if none could be timed -- always
    logged); with none it is a plain ``AlignmentResult``, exactly as before.

    ``on_quality_report`` (issue #36) is handed the same
    :class:`~music_video_maker.alignment_quality.AlignmentQualityReport` this
    function already computes and logs, before returning -- an injectable
    seam rather than a change to the return type, so every existing caller
    (which reads the result as a plain ``AlignmentResult``) is unaffected.
    The review page is the first caller: it needs the structured findings
    (segment, severity, message), not the log lines :func:`log_report`
    already writes. ``None`` (the default) matches every call site that
    predates this and costs nothing.

    ``transcript_file`` (issue #105 part 2) is a transcript of the vocal stem
    that ``python -m music_video_maker.draft_lyrics`` wrote off the render
    path (``*.words.json``). It is read, never produced, here: it adds the
    quality report's ``transcript_*`` findings and changes no timestamp.

    ``counterpoint_placement`` (issue #129, opt-in) picks how a stream with no
    ``@on`` anchors is placed: ``"proportional"`` (default, byte-identical to
    before) or ``"call-and-response"`` -- see :data:`COUNTERPOINT_PLACEMENTS`.
    Explicit anchors always win over it, stream by stream.

    ``refine_spine_onsets`` (issue #129, opt-in, default ``False``) moves the
    first word of each ``[simultaneously]`` spine line to the loudness onset
    found between the previous word's end and its own end -- see
    :mod:`music_video_maker.spine_onsets`. Applied before ``overrides`` (an
    authored correction always wins) and before counterpoint is derived (so
    the concurrent streams follow the refined spine). No other word moves.
    ``loudness_reader`` is that step's injectable audio seam; it is never
    called unless ``refine_spine_onsets`` is set.
    """
    if counterpoint_placement not in COUNTERPOINT_PLACEMENTS:
        raise ValueError(
            f"counterpoint_placement must be one of {list(COUNTERPOINT_PLACEMENTS)}; "
            f"got {counterpoint_placement!r}"
        )
    audio_path = Path(audio_file)
    streams = _resolve_counterpoint(lyric_lines, counterpoint)

    non_empty = [line for line in lyric_lines if line.text and line.text.strip()]
    skipped = len(lyric_lines) - len(non_empty)
    if skipped:
        logger.info("Skipping %d empty lyric line(s) before alignment", skipped)

    if not non_empty:
        logger.warning("No non-empty lyric lines to align; returning an empty AlignmentResult")
        if streams:
            logger.error(
                "%d counterpoint stream(s) were supplied but there are no spine lyric "
                "lines to align them against; their timing cannot be derived and they "
                "are dropped",
                len(streams),
            )
        empty_result = AlignmentResult(segments=(), track_duration=_probe_duration(audio_path))
        empty_report = alignment_quality.evaluate_alignment_quality(empty_result)
        alignment_quality.log_report(empty_report, context=str(audio_path))
        if on_quality_report is not None:
            on_quality_report(empty_report)
        return empty_result

    text_blob = "\n".join(line.text.strip() for line in non_empty)

    # Positional word -> source-character map. Forced alignment never adds,
    # drops, or reorders words -- regroup only changes how they are grouped
    # into segments -- so a flat left-to-right walk correctly attributes each
    # output segment's words back to the LyricLine(s) they came from even
    # when stable-ts merges or splits relative to our original line breaks.
    word_owner = [line.characters for line in non_empty for _ in line.text.split()]
    # Issue #101: the same positional walk also carries whether that line's
    # characters were AUTHORED (a tag was in force) or merely defaulted to the
    # configured lead. One list comprehension per fact over the same two loops,
    # so the two can only ever disagree if the lyric lines themselves do.
    word_authored = [line.characters_authored for line in non_empty for _ in line.text.split()]

    # The same positional walk, keyed by LyricLine.index, is what lets a
    # counterpoint stream find the *span* its spine lines were aligned to.
    # Built here, from the same `non_empty` list, so the two views can never
    # disagree about which word position belongs to which line.
    line_word_ranges = _line_word_ranges(non_empty)

    if model is None:
        model = _load_model(model_size)

    logger.info(
        "Running forced alignment: audio=%s lines=%d model_size=%s language=%s",
        audio_path,
        len(non_empty),
        model_size,
        language,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        raw_result = model.align(  # type: ignore[attr-defined]
            str(audio_path),
            text_blob,
            language=language,
            suppress_silence=True,
            regroup=True,
        )
    for caught_warning in caught:
        logger.warning(
            "stable-ts warning during alignment of %s (%d line(s)): %s",
            audio_path,
            len(non_empty),
            caught_warning.message,
        )

    segments, segment_word_ranges, segment_word_positions = _build_segments(
        raw_result,
        word_owner,
        word_authored,
        default_characters=non_empty[0].characters,
        default_authored=non_empty[0].characters_authored,
        lyric_words=[word for line in non_empty for word in line.text.split()],
    )
    if refine_spine_onsets and streams:
        segments = _refine_spine_line_starts(
            segments,
            streams,
            line_word_ranges,
            segment_word_positions,
            audio_path,
            loudness_reader,
        )
    if overrides:
        # Issue #42: authored corrections, applied BEFORE quality evaluation
        # and counterpoint derivation so both judge the corrected timeline.
        segments = _apply_overrides(segments, overrides)
    track_duration = _resolve_track_duration(audio_path, segments)

    concurrent_segments = (
        _build_concurrent_segments(
            streams,
            segments,
            segment_word_ranges,
            line_word_ranges,
            track_duration,
            segment_word_positions=segment_word_positions,
            counterpoint_placement=counterpoint_placement,
        )
        if streams
        else ()
    )

    result: AlignmentResult
    # Typed by what the *lyrics* contain, not by what could be derived: a
    # level-3 file whose streams were all dropped must still read as a
    # counterpoint file (with an empty tuple and a logged reason), never as a
    # plain one that happens to look fine.
    if streams:
        result = CounterpointAlignmentResult(
            segments=segments,
            track_duration=track_duration,
            concurrent_segments=concurrent_segments,
        )
    else:
        result = AlignmentResult(segments=segments, track_duration=track_duration)

    voiced_pct = (result.voiced_duration / track_duration * 100.0) if track_duration else 0.0
    logger.info(
        "Alignment complete: %d segment(s), voiced=%.2fs / track=%.2fs (%.1f%%)"
        "%s",
        len(result.segments),
        result.voiced_duration,
        result.track_duration,
        voiced_pct,
        (
            f", plus {len(concurrent_segments)} counterpoint segment(s) from "
            f"{len(streams)} concurrent stream(s)"
            if concurrent_segments
            else ""
        ),
    )

    word_confidences = _extract_word_confidences(raw_result)
    quality_report = alignment_quality.evaluate_alignment_quality(
        result,
        low_confidence_words=word_confidences,
        # Issue #71: the master itself is the only thing that can answer "is
        # there a voice where you just placed this lyric". Every other check
        # here reasons about timing and text, and all of them passed the
        # phantom closing line "Deathless" placed 12s into the fadeout.
        audio_path=audio_path,
        transcript=(
            transcript_witness.load_transcript(transcript_file)
            if transcript_file is not None
            else None
        ),
    )
    alignment_quality.log_report(quality_report, context=str(audio_path))
    if on_quality_report is not None:
        on_quality_report(quality_report)
    alignment_quality.raise_if_blocking(quality_report, strict=strict_alignment)

    return result


def _refine_spine_line_starts(
    segments: tuple[AlignedSegment, ...],
    streams: Sequence[CounterpointStream],
    line_word_ranges: dict[int, tuple[int, int]],
    segment_word_positions: Sequence[_WordPositions],
    audio_path: Path,
    reader: spine_onsets.LoudnessReader | None,
) -> tuple[AlignedSegment, ...]:
    """Issue #129: each spine line's first aligned word, to its onset."""
    first_word_of: dict[int, tuple[int, int]] = {}
    for seg_i, positions in enumerate(segment_word_positions):
        for offset, position in positions:
            first_word_of.setdefault(position, (seg_i, offset))
    spine_lines = sorted({i for stream in streams for i in stream.spine_line_indices})
    targets = []
    for line_index in spine_lines:
        first, last = line_word_ranges.get(line_index, (0, 0))
        hit = next((first_word_of[p] for p in range(first, last) if p in first_word_of), None)
        if hit is not None:
            targets.append((line_index, *hit))
    refined, moves = spine_onsets.refine_line_starts(segments, targets, audio_path, reader=reader)
    for move in moves:
        logger.info(
            "Spine line %d: '%s' start %.2fs -> %.2fs (loudness onset, #129)",
            move.line_index,
            move.word,
            move.before,
            move.after,
        )
    logger.info(
        "Spine onset refinement: %d of %d spine line start(s) moved", len(moves), len(targets)
    )
    return refined


def _resolve_counterpoint(
    lyric_lines: Sequence[LyricLine],
    counterpoint: Sequence[CounterpointStream] | None,
) -> tuple[CounterpointStream, ...]:
    """Explicit argument wins; otherwise read the streams off the lines when
    they arrived as a ``LyricsDocument`` (see this module's docstring)."""
    if counterpoint is not None:
        return tuple(counterpoint)
    return tuple(getattr(lyric_lines, "counterpoint", ()))


def _line_word_ranges(non_empty: Sequence[LyricLine]) -> dict[int, tuple[int, int]]:
    """``LyricLine.index`` -> half-open ``[first, last)`` **word position** in
    the flat text blob handed to stable-ts.

    Word position is a third index space, distinct from both ``LyricLine``
    and ``AlignedSegment`` indices; it exists only inside this module and is
    never exposed. Keyed by ``LyricLine.index`` rather than by position in
    ``non_empty`` on purpose -- a caller that dropped empty lines must not
    shift what a counterpoint stream's ``spine_line_indices`` refer to.
    """
    ranges: dict[int, tuple[int, int]] = {}
    position = 0
    for line in non_empty:
        count = len(line.text.split())
        ranges[line.index] = (position, position + count)
        position += count
    return ranges


def _word_time_by_position(
    segments: Sequence[AlignedSegment],
    segment_word_ranges: Sequence[tuple[int, int]],
    segment_word_positions: Sequence[_WordPositions] | None = None,
) -> dict[int, WordTiming]:
    """Word position -> its aligned timing, for the positions that have one.

    ``segment_word_positions`` (issue #130) is :func:`_build_segments`'s map
    of which lyric word position(s) each aligned word times. A punctuation-only
    lyric token (``-``) has none and gets no entry -- it has no timing of its
    own to give. A lyric word the aligner split across two words gets the
    span of both.

    Without that map (``None``), the positional rule: a segment whose word
    count disagrees with its recorded range (stable-ts is not supposed to add
    or drop words, but a fake/degraded result can) is skipped rather than
    trusted, so a mismatch degrades to the coarser segment-bounds fallback
    instead of mis-timing every later word.
    """
    if segment_word_positions is None:
        segment_word_positions = _positional_word_positions(segments, segment_word_ranges)
    by_position: dict[int, WordTiming] = {}
    for segment, positions in zip(segments, segment_word_positions, strict=False):
        for offset, position in positions:
            if offset >= len(segment.words):
                continue
            word = segment.words[offset]
            earlier = by_position.get(position)
            if earlier is not None:
                word = replace(
                    earlier,
                    start=min(earlier.start, word.start),
                    end=max(earlier.end, word.end),
                )
            by_position[position] = word
    return by_position


def _positional_word_positions(
    segments: Sequence[AlignedSegment], segment_word_ranges: Sequence[tuple[int, int]]
) -> tuple[_WordPositions, ...]:
    """The pre-#130 rule: word ``k`` of a segment times position ``start + k``,
    trusted only when the segment's word count matches its range."""
    out: list[_WordPositions] = []
    for segment, (start_pos, end_pos) in zip(segments, segment_word_ranges, strict=False):
        if len(segment.words) != end_pos - start_pos:
            if segment.words:
                logger.debug(
                    "Segment %d has %d word timing(s) for %d transcript word(s); "
                    "not using it for counterpoint word mapping",
                    segment.index,
                    len(segment.words),
                    end_pos - start_pos,
                )
            out.append(())
            continue
        out.append(tuple((offset, start_pos + offset) for offset in range(len(segment.words))))
    return tuple(out)


def _spine_span(
    stream: CounterpointStream,
    segments: Sequence[AlignedSegment],
    segment_word_ranges: Sequence[tuple[int, int]],
    line_word_ranges: dict[int, tuple[int, int]],
    segment_word_positions: Sequence[_WordPositions] | None = None,
) -> tuple[float, float] | None:
    """The ``(start, end)`` of the spine text this stream is sung over.

    Word timings first (tight, and immune to stable-ts having regrouped a
    spine line together with a neighbouring non-block line), segment bounds
    as the fallback. ``None`` -- always logged -- when the span cannot be
    established at all, in which case the stream is dropped rather than
    given invented timings.
    """
    known = [i for i in stream.spine_line_indices if i in line_word_ranges]
    missing = [i for i in stream.spine_line_indices if i not in line_word_ranges]
    if missing:
        logger.error(
            "Counterpoint stream (block %d, stream %d, voices=%s) names spine line "
            "index/indices %s that are not in the aligned lyric lines -- LyricLine "
            "index space and the lines actually handed to align() disagree",
            stream.block_index,
            stream.stream_index,
            list(stream.characters),
            missing,
        )
    if not known:
        return None

    first_pos = min(line_word_ranges[i][0] for i in known)
    end_pos = max(line_word_ranges[i][1] for i in known)
    if end_pos <= first_pos:
        logger.warning(
            "Counterpoint stream (block %d, stream %d) has a spine with no words; "
            "dropping it",
            stream.block_index,
            stream.stream_index,
        )
        return None

    by_position = _word_time_by_position(segments, segment_word_ranges, segment_word_positions)
    starts = [by_position[p].start for p in range(first_pos, end_pos) if p in by_position]
    ends = [by_position[p].end for p in range(first_pos, end_pos) if p in by_position]
    if starts and ends:
        return min(starts), max(ends)

    covering = [
        segment
        for segment, (a, b) in zip(segments, segment_word_ranges, strict=False)
        if a < end_pos and b > first_pos
    ]
    if not covering:
        logger.error(
            "Counterpoint stream (block %d, stream %d) has no aligned segment covering "
            "its spine words (positions %d-%d); dropping it",
            stream.block_index,
            stream.stream_index,
            first_pos,
            end_pos,
        )
        return None
    return min(s.start for s in covering), max(s.end for s in covering)


def _build_concurrent_segments(
    streams: Sequence[CounterpointStream],
    segments: Sequence[AlignedSegment],
    segment_word_ranges: Sequence[tuple[int, int]],
    line_word_ranges: dict[int, tuple[int, int]],
    track_duration: float | None = None,
    *,
    segment_word_positions: Sequence[_WordPositions] | None = None,
    counterpoint_placement: str = "proportional",
) -> tuple[ConcurrentSegment, ...]:
    """Give every concurrent stream timings derived from its spine.

    Without interleave anchors the distribution is **proportional by word**
    across the span (issue #33 open question 2): every word of the stream gets
    an equal slice, and each written line becomes one
    :class:`ConcurrentSegment` covering its words. That is a deliberate
    approximation -- the aligner never heard this voice on its own, so no
    lip-sync accuracy claim is made about it, and the honest cheap rule beats
    an invented precise-looking one.

    With anchors (issue #129) the stream is placed piecewise instead -- see
    :func:`_anchored_time_map`. Still arithmetic, still not measured; the
    segments record ``placement="anchored"`` and how many anchors they rest on.

    With ``counterpoint_placement="call-and-response"`` (issue #129) a stream
    that has no anchors is placed line by line instead -- see
    :func:`_call_and_response_spans`; anchors, where given, still win.
    """
    next_index = max((s.index for s in segments), default=-1) + 1
    built: list[ConcurrentSegment] = []
    by_position = (
        _word_time_by_position(segments, segment_word_ranges, segment_word_positions)
        if counterpoint_placement == "call-and-response"
        or any(stream.anchors for stream in streams)
        else {}
    )

    for stream in streams:
        span = _spine_span(
            stream, segments, segment_word_ranges, line_word_ranges, segment_word_positions
        )
        if span is None:
            continue
        start, end = span
        total_words = stream.word_count
        if total_words == 0:
            logger.warning(
                "Counterpoint stream (block %d, stream %d, voices=%s) has no words; "
                "skipping it",
                stream.block_index,
                stream.stream_index,
                list(stream.characters),
            )
            continue
        if end - start <= 0.0:
            logger.warning(
                "Counterpoint stream (block %d, stream %d, voices=%s) sits over a spine "
                "span of %.3fs (%.3f -> %.3f); its timings cannot be distributed, so it "
                "is dropped rather than given zero-length segments",
                stream.block_index,
                stream.stream_index,
                list(stream.characters),
                end - start,
                start,
                end,
            )
            continue

        per_word = (end - start) / total_words

        def time_at(position: float, start: float = start, per_word: float = per_word) -> float:
            return start + position * per_word

        placement, anchor_count = "proportional", 0
        if stream.anchors:
            anchored = _anchored_time_map(
                stream, start, end, by_position, line_word_ranges, track_duration
            )
            if anchored is not None:
                time_at, anchor_count = anchored
                placement = "anchored"
                logger.info(
                    "Counterpoint stream (block %d, stream %d, voices=%s) placed from %d "
                    "interleave anchor(s) pinned to the aligned spine: derived, not measured",
                    stream.block_index,
                    stream.stream_index,
                    list(stream.characters),
                    anchor_count,
                )

        line_spans: list[tuple[float, float]] | None = None
        if counterpoint_placement == "call-and-response" and placement == "proportional":
            line_spans = _call_and_response_spans(
                stream, by_position, line_word_ranges, track_duration
            )
            if line_spans is not None:
                placement = "call-and-response"
                logger.info(
                    "Counterpoint stream (block %d, stream %d, voices=%s) placed "
                    "call-and-response, line by line against the spine: derived, not measured",
                    stream.block_index,
                    stream.stream_index,
                    list(stream.characters),
                )

        cursor = 0
        for line_number, text in enumerate(stream.texts):
            words = text.split()
            if not words:
                continue
            if line_spans is not None:
                line_start, line_end = line_spans[line_number]
                width = (line_end - line_start) / len(words)
                seg_start, seg_end = line_start, line_end
                timings = tuple(
                    WordTiming(
                        word=word,
                        start=line_start + offset * width,
                        end=line_start + (offset + 1) * width,
                    )
                    for offset, word in enumerate(words)
                )
            else:
                seg_start = time_at(cursor)
                seg_end = time_at(cursor + len(words))
                timings = tuple(
                    WordTiming(
                        word=word,
                        start=time_at(cursor + offset),
                        end=time_at(cursor + offset + 1),
                    )
                    for offset, word in enumerate(words)
                )
            cursor += len(words)
            built.append(
                ConcurrentSegment(
                    index=next_index,
                    text=text,
                    start=seg_start,
                    end=seg_end,
                    words=timings,
                    characters=stream.characters,
                    # A concurrent stream exists only because someone wrote a
                    # ``[Name]`` sub-block tag for it, so its characters are
                    # authored by construction (issue #101).
                    characters_authored=True,
                    spine_segment_indices=tuple(
                        s.index for s in segments if s.start < seg_end and s.end > seg_start
                    ),
                    stream_index=stream.stream_index,
                    block_index=stream.block_index,
                    placement=placement,
                    anchor_count=anchor_count,
                )
            )
            next_index += 1

    if built:
        logger.info(
            "Derived %d counterpoint segment(s) from %d concurrent stream(s) by "
            "%s across their spine spans",
            len(built),
            len(streams),
            (
                "proportional distribution"
                if all(s.placement == "proportional" for s in built)
                else "call-and-response placement"
                if all(s.placement == "call-and-response" for s in built)
                else "interleave anchors, call-and-response and proportional distribution"
            ),
        )
    return tuple(built)


def _call_and_response_spans(
    stream: CounterpointStream,
    by_position: dict[int, WordTiming],
    line_word_ranges: dict[int, tuple[int, int]],
    track_duration: float | None,
) -> list[tuple[float, float]] | None:
    """One ``(start, end)`` per written line of ``stream``, answering the spine
    (issue #129); ``None`` -- logged, caller falls back to proportional -- when
    the rule does not fit.

    In this kind of section the second voice sings in the gaps of the spine:
    line *i* **starts on the held last word of spine line i** and **ends
    :data:`CALL_RESPONSE_OVERLAP_SECONDS` past the start of the next spine
    phrase** (the first word of spine line *i+1*; for the block's last line,
    the first spine line after the block, or the end of the spine if there is
    none). A line never runs into the next one. Derived, not measured.

    Needs one spine line per written line and every word it reads timed.
    """

    def fall_back(reason: str) -> None:
        logger.warning(
            "Counterpoint stream (block %d, stream %d, voices=%s): %s; placing it by "
            "proportional distribution instead of call-and-response",
            stream.block_index,
            stream.stream_index,
            list(stream.characters),
            reason,
        )

    lines = stream.texts
    spine = stream.spine_line_indices
    if not lines or len(lines) != len(spine):
        fall_back(
            f"it has {len(lines)} line(s) against {len(spine)} spine line(s), and "
            "call-and-response answers the spine one line to one line"
        )
        return None

    def last_timed(rng: tuple[int, int] | None) -> WordTiming | None:
        # A trailing dash is a lyric word nothing was timed for (it rides with
        # the next word), so "the last word" is the last one with a timing.
        for position in range(rng[1] - 1, rng[0] - 1, -1) if rng else ():
            if position in by_position:
                return by_position[position]
        return None

    def first_timed(rng: tuple[int, int] | None) -> WordTiming | None:
        for position in range(rng[0], rng[1]) if rng else ():
            if position in by_position:
                return by_position[position]
        return None

    starts: list[float] = []
    next_starts: list[float | None] = []
    spine_end: float | None = None
    for i, line_index in enumerate(spine):
        rng = line_word_ranges.get(line_index)
        last = last_timed(rng)
        if last is None:
            fall_back(f"spine line {line_index} has no aligned last word to start on")
            return None
        starts.append(last.start)
        spine_end = last.end
        if i + 1 < len(spine):
            nrng = line_word_ranges.get(spine[i + 1])
            first = first_timed(nrng)
            if first is None:
                fall_back(f"spine line {spine[i + 1]} has no aligned first word")
                return None
            next_starts.append(first.start)
        else:
            after = [k for k in line_word_ranges if k > line_index]
            first = first_timed(line_word_ranges[min(after)]) if after else None
            next_starts.append(first.start if first is not None else None)

    spans: list[tuple[float, float]] = []
    for i, start in enumerate(starts):
        nxt = next_starts[i]
        end = (nxt if nxt is not None else (spine_end or start)) + CALL_RESPONSE_OVERLAP_SECONDS
        if i + 1 < len(starts):
            end = min(end, starts[i + 1])
        if track_duration is not None:
            end = min(end, track_duration)
        if end <= start:
            fall_back(f"line {i + 1} would run for {end - start:.3f}s")
            return None
        spans.append((start, end))
    return spans


def _anchored_time_map(
    stream: CounterpointStream,
    span_start: float,
    span_end: float,
    by_position: dict[int, WordTiming],
    line_word_ranges: dict[int, tuple[int, int]],
    track_duration: float | None,
) -> tuple[Callable[[float], float], int] | None:
    """A stream-position -> time map pinned by the stream's anchors (#129).

    Each anchor pins a stream position (word + syllable fraction) to a spine
    time (the aligned spine word's start, plus the same syllable fraction of
    its duration -- syllables split a word's duration evenly). Between pins,
    time is linear in stream position: the words in between share the
    interval evenly. Outside the outermost pins the stream keeps the rate of
    the nearest pinned interval (with a single pin, the spine span's edge
    supplies the other end of that interval), except that it never starts
    before the spine's span and never runs past the end of the track. It may
    run past the spine's *end*: a counter-line that outlasts the spine is
    exactly what anchors can express and the proportional rule cannot.

    Returns ``None`` -- logged, and the caller falls back to proportional --
    when no anchor can be honoured or the pins contradict the aligned spine
    (a later stream point pinned no later than an earlier one).
    """
    pins: list[tuple[float, float]] = []
    for anchor in stream.anchors:
        line_range = line_word_ranges.get(anchor.spine_line_index)
        word = (
            by_position.get(line_range[0] + anchor.spine_word)
            if line_range is not None
            else None
        )
        if word is None:
            logger.warning(
                "Counterpoint stream (block %d, stream %d) interleave anchor %s: its spine "
                "word (line %d, word %d) has no aligned timing; dropping this anchor rather "
                "than guessing a time for it",
                stream.block_index,
                stream.stream_index,
                anchor.source,
                anchor.spine_line_index,
                anchor.spine_word,
            )
            continue
        fraction = anchor.spine_syllable / anchor.spine_syllables
        pins.append((anchor.stream_position, word.start + fraction * (word.end - word.start)))

    def fall_back(reason: str) -> None:
        logger.warning(
            "Counterpoint stream (block %d, stream %d, voices=%s): %s; placing it by "
            "proportional distribution instead of its interleave anchors",
            stream.block_index,
            stream.stream_index,
            list(stream.characters),
            reason,
        )

    if not pins:
        fall_back("none of its interleave anchors could be pinned to the aligned spine")
        return None
    pins.sort()
    total = float(stream.word_count)
    provisional = _pinned_points(pins, span_start, span_end, total, track_duration)
    if isinstance(provisional, str):
        fall_back(provisional)
        return None

    # A pin on a syllable falls inside a word. Interpolating straight through
    # it would put a kink in the middle of that word, and the word's own
    # timing would then place the syllable somewhere else. So the word that
    # holds the syllable is given one rate (its duration under the provisional
    # map) and pinned at both its edges, which puts the syllable exactly where
    # the anchor says when the word's duration is split evenly by syllable.
    whole_word_pins: list[tuple[float, float]] = []
    for position, pinned_time in pins:
        word_index = int(position)
        fraction = position - word_index
        if fraction == 0.0:
            whole_word_pins.append((position, pinned_time))
            continue
        duration = _interpolate(provisional, word_index + 1) - _interpolate(
            provisional, word_index
        )
        whole_word_pins.append((float(word_index), pinned_time - fraction * duration))
        whole_word_pins.append((float(word_index + 1), pinned_time + (1 - fraction) * duration))
    points = _pinned_points(whole_word_pins, span_start, span_end, total, track_duration)
    if isinstance(points, str):
        fall_back(points)
        return None

    def time_at(position: float) -> float:
        return _interpolate(points, position)

    return time_at, len(pins)


def _pinned_points(
    pins: Sequence[tuple[float, float]],
    span_start: float,
    span_end: float,
    total: float,
    track_duration: float | None,
) -> list[tuple[float, float]] | str:
    """Pins plus the two ends of the stream, or the reason that cannot be done.

    Outside the outermost pins the stream keeps the rate of the nearest pinned
    interval; with one pin, the span edge on the other side supplies it. The
    head never starts before ``span_start``; the tail never passes the track.
    """
    for (p0, t0), (p1, t1) in zip(pins, pins[1:], strict=False):
        if not (p1 > p0 and t1 > t0):
            return (
                f"its interleave anchors contradict the aligned spine (stream position "
                f"{p0:.2f} pinned at {t0:.3f}s, {p1:.2f} at {t1:.3f}s)"
            )
    points = list(pins)
    first_pos, first_t = points[0]
    if first_pos > 0:
        if len(points) >= 2:
            rate = (points[1][1] - first_t) / (points[1][0] - first_pos)
            head = max(span_start, first_t - first_pos * rate)
        else:
            head = span_start
        if head >= first_t:
            return (
                f"its first anchor pins stream position {first_pos:.2f} at {first_t:.3f}s, "
                f"no later than the spine's start ({span_start:.3f}s)"
            )
        points.insert(0, (0.0, head))
    last_pos, last_t = points[-1]
    if last_pos < total:
        if len(points) >= 2:
            rate = (last_t - points[-2][1]) / (last_pos - points[-2][0])
            tail = last_t + (total - last_pos) * rate
        else:
            tail = span_end
        if track_duration is not None and track_duration > last_t:
            tail = min(tail, track_duration)
        if tail <= last_t:
            return (
                f"its last anchor pins stream position {last_pos:.2f} at {last_t:.3f}s, "
                "leaving no time for the words after it"
            )
        points.append((total, tail))
    return points


def _interpolate(points: Sequence[tuple[float, float]], position: float) -> float:
    """Piecewise-linear time at ``position`` through ``points`` (sorted)."""
    for (p0, t0), (p1, t1) in zip(points, points[1:], strict=False):
        if position <= p1:
            return t0 + (position - p0) * (t1 - t0) / (p1 - p0)
    return points[-1][1]


def _extract_word_confidences(
    raw_result: object,
) -> tuple[alignment_quality.LowConfidenceWord, ...]:
    """Pull stable-ts's own per-word alignment ``probability`` off every word
    in the raw result, before it's discarded by :func:`_build_segments`
    (this project's ``contracts.WordTiming`` has no field for it -- see
    ``alignment_quality``'s module docstring). Returns one entry per word
    that *has* a probability -- filtering down to the actually-low ones is
    ``alignment_quality.evaluate_alignment_quality``'s job, not this
    extraction step. Defensive: stable-ts types ``probability`` as
    ``Optional[float]``, so a word with none is skipped here, never treated
    as automatically low-confidence.
    """
    raw_segments = list(getattr(raw_result, "segments", None) or [])
    confidences: list[alignment_quality.LowConfidenceWord] = []
    for segment_index, raw_segment in enumerate(raw_segments):
        for raw_word in list(getattr(raw_segment, "words", None) or []):
            probability = getattr(raw_word, "probability", None)
            if probability is None:
                continue
            confidences.append(
                alignment_quality.LowConfidenceWord(
                    segment_index=segment_index,
                    word=str(getattr(raw_word, "word", "")),
                    start=float(getattr(raw_word, "start", 0.0)),
                    end=float(getattr(raw_word, "end", 0.0)),
                    probability=float(probability),
                )
            )
    return tuple(confidences)


def _normalise(text: str) -> str:
    """Letters and digits only, casefolded: what forced alignment can be
    trusted to hand back unchanged however it regroups punctuation and
    spacing."""
    return "".join(ch for ch in text.casefold() if ch.isalnum())


def _map_units_to_lyric_words(
    lyric_words: Sequence[str], units: Sequence[str]
) -> tuple[list[list[int]], list[list[int]]] | None:
    """Match the aligner's words (``units``) to the lyric's words by their
    text, not their position (issue #130).

    Returns ``(owned, touched)``, one list per unit. ``owned`` partitions the
    lyric positions among the units, in order: a lyric word belongs to the
    unit holding its first letter, and a punctuation-only lyric word (no
    letters: ``-``, ``--``, an en or em dash) to the unit of the next lyric
    word that has letters -- stable-ts merges such a token into the word after
    it -- or, at the very end, the previous one. ``touched`` is every lyric
    position a unit holds a letter of, which is what that unit's timing
    measures; a punctuation-only lyric word is never touched, because nothing
    was timed for it.

    ``None`` when the letters of the two sides differ: the aligner did not
    hand back the lyric's text, and the caller falls back to position.
    """
    lyric_norm = [_normalise(word) for word in lyric_words]
    unit_norm = [_normalise(unit) for unit in units]
    if "".join(lyric_norm) != "".join(unit_norm) or not any(lyric_norm):
        return None

    unit_of_char: list[int] = []
    for unit_index, norm in enumerate(unit_norm):
        unit_of_char.extend([unit_index] * len(norm))

    owned: list[list[int]] = [[] for _ in units]
    touched: list[list[int]] = [[] for _ in units]
    first_unit: list[int | None] = []
    char = 0
    for position, norm in enumerate(lyric_norm):
        if not norm:
            first_unit.append(None)
            continue
        first_unit.append(unit_of_char[char])
        for unit_index in sorted(set(unit_of_char[char : char + len(norm)])):
            touched[unit_index].append(position)
        char += len(norm)

    following: int | None = None
    for position in range(len(lyric_norm) - 1, -1, -1):
        if first_unit[position] is None:
            first_unit[position] = following
        else:
            following = first_unit[position]
    preceding: int | None = None
    for position, unit_index in enumerate(first_unit):
        if unit_index is None:
            first_unit[position] = preceding
        else:
            preceding = unit_index
    for position, unit_index in enumerate(first_unit):
        owned[unit_index].append(position)  # type: ignore[index]
    return owned, touched


def _build_segments(
    raw_result: object,
    word_owner: list[tuple[str, ...]],
    word_authored: list[bool],
    *,
    default_characters: tuple[str, ...],
    default_authored: bool = False,
    lyric_words: Sequence[str] | None = None,
) -> tuple[tuple[AlignedSegment, ...], tuple[tuple[int, int], ...], tuple[_WordPositions, ...]]:
    """Convert the raw stable-ts result into ``AlignedSegment``s, and report
    the half-open word-position range each one consumed, and which lyric word
    position(s) each of its words times.

    The ranges are the same left-to-right walk the character attribution
    already does, surfaced rather than thrown away: counterpoint (issue #33)
    needs to map a *lyric line* to the segments that timed it, and
    recomputing that walk somewhere else is how the two would drift apart.

    Issue #130: the walk counts **lyric** words, matched to the aligner's
    words by text (:func:`_map_units_to_lyric_words`), not one lyric word per
    aligned word. Forced alignment does not add, drop or reorder *letters*,
    but it does regroup punctuation: a standalone ``-`` in the lyrics comes
    back merged into the next word (``" - Don't"``), and counting aligned
    words then gave every later word its neighbour's timing and line. When
    the aligner keeps one word per lyric word -- every alignment without a
    punctuation-only token -- the two walks are the same walk, and nothing
    moves. When the letters disagree (not seen from stable-ts; a degraded or
    fake result), the old positional walk is used, logged.

    Segment ``text`` and ``words`` are always the aligner's own, untouched.
    """
    raw_segments = list(getattr(raw_result, "segments", None) or [])

    # Units: each segment's timed words, or for a segment with no word
    # timings, the words of its text -- the same thing the range walk counts.
    seg_units: list[list[str]] = []
    for raw_segment in raw_segments:
        raw_words = list(getattr(raw_segment, "words", None) or [])
        seg_units.append(
            [str(w.word) for w in raw_words]
            if raw_words
            else str(raw_segment.text).strip().split()
        )
    flat_units = [unit for units in seg_units for unit in units]
    mapping = (
        _map_units_to_lyric_words(lyric_words, flat_units) if lyric_words is not None else None
    )
    if mapping is None and lyric_words is not None and raw_segments:
        logger.warning(
            "Aligned words do not spell the lyric text (%d aligned word(s), %d lyric "
            "word(s)); mapping them back to lyric lines by position instead",
            len(flat_units),
            len(lyric_words),
        )

    segments: list[AlignedSegment] = []
    word_ranges: list[tuple[int, int]] = []
    word_positions: list[_WordPositions] = []
    word_ptr = 0
    # A second pointer, deliberately: character attribution has always
    # advanced only on segments that carry word timings, and changing that
    # would move faces around. The range pointer additionally counts the
    # words of a timing-less segment's *text*, so the transcript positions
    # stay aligned with the text blob even then.
    range_ptr = 0
    unit_ptr = 0
    last_characters = default_characters
    last_authored = default_authored

    for i, raw_segment in enumerate(raw_segments):
        raw_words = list(getattr(raw_segment, "words", None) or [])
        word_timings = tuple(
            WordTiming(word=w.word, start=float(w.start), end=float(w.end)) for w in raw_words
        )

        text = str(raw_segment.text).strip()
        n_units = len(seg_units[i])
        if mapping is not None:
            owned_lists, touched_lists = mapping
            owned = [p for u in range(unit_ptr, unit_ptr + n_units) for p in owned_lists[u]]
            span = len(owned)
            # The segment's singer is its first *lettered* lyric word's line:
            # a dash owned at the head of the segment belongs to the line
            # before it as often as not.
            first_lettered = next(
                (p for u in range(unit_ptr, unit_ptr + n_units) for p in touched_lists[u]),
                range_ptr,
            )
            owner_offset = max(0, first_lettered - range_ptr)
            positions: _WordPositions = (
                tuple(
                    (offset, p)
                    for offset in range(n_units)
                    for p in touched_lists[unit_ptr + offset]
                )
                if raw_words
                else ()
            )
        else:
            span = n_units
            owner_offset = 0
            positions = (
                tuple((offset, range_ptr + offset) for offset in range(n_units))
                if raw_words
                else ()
            )
        unit_ptr += n_units
        word_ranges.append((range_ptr, range_ptr + span))
        range_ptr += span
        word_positions.append(positions)

        if raw_words and word_owner:
            owner_index = min(word_ptr + owner_offset, len(word_owner) - 1)
            characters = word_owner[owner_index]
            # Issue #101: read at the same index, never recomputed -- a
            # segment's "was this tagged" answer must come from the same
            # lyric line its characters came from.
            authored = (
                word_authored[owner_index] if owner_index < len(word_authored) else last_authored
            )
            word_ptr += span
        else:
            characters = last_characters
            authored = last_authored
        last_characters = characters
        last_authored = authored

        segments.append(
            AlignedSegment(
                index=i,
                text=text,
                start=float(raw_segment.start),
                end=float(raw_segment.end),
                words=word_timings,
                characters=characters,
                characters_authored=authored,
            )
        )

    return tuple(segments), tuple(word_ranges), tuple(word_positions)


def _resolve_track_duration(audio_path: Path, segments: tuple[AlignedSegment, ...]) -> float:
    track_duration = _probe_duration(audio_path)
    if segments:
        max_end = max(s.end for s in segments)
        if track_duration < max_end:
            logger.warning(
                "Probed track_duration=%.2fs is shorter than last aligned segment end=%.2fs "
                "(%s); using the segment end instead",
                track_duration,
                max_end,
                audio_path,
            )
            track_duration = max_end
    return track_duration


def _probe_duration(audio_path: Path) -> float:
    """Read WAV duration via the stdlib ``wave`` module -- no ffmpeg/pydub needed.

    Degrades gracefully (logs and returns ``0.0``) for non-WAV or unreadable
    files rather than crashing Stage 1 over a duration probe.
    """
    try:
        with wave.open(str(audio_path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate() or 1
            return frames / float(rate)
    except (wave.Error, OSError) as exc:
        logger.warning(
            "Could not probe audio duration for %s (%s); defaulting track_duration to 0.0",
            audio_path,
            exc,
        )
        return 0.0


def _load_model(model_size: str) -> object:
    """Lazily import and load a stable-ts model. Requires the ``[align]`` extra."""
    try:
        import stable_whisper  # noqa: PLC0415 -- deliberately lazy, see module docstring
    except ImportError as exc:
        logger.error(
            "stable-ts is not installed; install the 'align' extra "
            "(pip install music-video-maker[align]) to run forced alignment"
        )
        raise RuntimeError(
            "stable-ts is not installed. Install the 'align' extra to run forced alignment, "
            "or inject a model= for testing."
        ) from exc

    logger.info("Loading stable-ts model size=%s", model_size)
    return stable_whisper.load_model(model_size)
