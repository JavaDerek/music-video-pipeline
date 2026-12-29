"""Stage 2b: deterministic multimodal prompt expansion (issue #5).

This is **pure string composition** -- no LLM, no API call, no inference of
any kind. `expand_prompt` is a plain, deterministic function that turns one
:class:`~music_video_maker.contracts.AudioChunk` into the exact text prompt
that will condition MiniMax H3, plus the reference-image path Stage 3 will
upload for it.

Per the blueprint (extended by issues #31, #32 and #53), the prompt is the
additive concatenation of, in order:

1. **Global Style** -- ``config.global_style``.
2. **Cinematography** -- ``config.cinematography`` (issue #53), e.g. ``"35mm
   film, shallow depth of field, warm natural light"``: the whole-video film
   look -- stock, lens, grade, lighting philosophy. Composed unconditionally
   right after Global Style, at the same fixed position on every chunk --
   this is film-level language, not shot-level, and giving it a stable
   position is what stops it drifting back into being free text inside
   ``global_style`` or ``shot`` the way it used to. ``None`` omits the
   sentence entirely.
3. **Narrative Concept** -- ``config.narrative_concept``, or this chunk's
   authored ``shot`` line when a shot plan supplies one, with this chunk's
   authored ``camera`` direction (issue #53) appended as a **trailing
   clause** on that same sentence, never as a separate one -- see "Camera
   direction" below.
4. **Setting** -- ``config.setting`` (issue #32), e.g. ``"London, UK --
   contemporary, overcast winter"``, narrowed to this chunk's own authored
   ``location`` (issue #78) when one was set -- see ``_setting_clause``'s own
   docstring for the substitution rule and why it must be substitution, never
   concatenation. Composed unconditionally, after the concept/shot sentence
   -- see ``_setting_clause``'s own docstring for why position matters here
   too -- so it lands on *every* chunk regardless of whether the chunk
   carries a lyric, a shot-plan line, or neither. That is the entire point of
   #32: geography is a whole-video property and must not be able to drift
   shot to shot. ``None``/blank for both ``setting`` and ``location`` omits
   the sentence entirely; it never fabricates a place.
5. **Active character state** -- name + role + visual descriptors of
   whichever cast member(s) are active for this chunk (lead vocalist, a
   background member such as the drummer injected for a specific shot, or --
   issue #33 levels 1-2 -- more than one name at once, e.g. two vocalists
   singing the same words). One active member composes exactly as before:
   name, role, then that member's **appearance direction** (issue #31) and
   **demeanour direction** (issue #74) in the same clause -- appearance first
   (``config.global_appearance`` then ``member.appearance``), demeanour
   second (``config.global_demeanour`` then this member's own
   ``member.demeanour``), all optional, comma-joined, any or all silently
   omitted if ``None``.

   **More than one active member** composes as one shared clause, never one
   clause per person: each member contributes its own ``name, role[,
   appearance][, demeanour]`` fragment (that member's own appearance and
   demeanour stay attached to that member, per #33's decision that
   resolution is incremental but per-character data must not blur together),
   the fragments are joined into a natural list ("A and B are the focus of
   this shot" / "A, B, and C are the focus of this shot"), and
   ``config.global_appearance``/``config.global_demeanour`` -- being
   whole-cast properties, not per-member ones -- are appended exactly once at
   the end of the shared clause rather than once per person.

   This clause **never asserts staging**. Per #33's recorded decision, `&`
   (or any multi-name chunk) states who is *audible*, not who is *visible*
   or how they are framed -- composing "both appear side by side" or "split
   screen" here would move an editorial decision the shot plan owns into
   what is supposed to read as a transcript. How multiple active characters
   are actually framed together is the shot line's job, already composed
   in part 3.
6. **Framing intent** (issue #97) -- ``ShotPlanEntry.framing``, an ordinal
   from :data:`FRAMING_LEVELS`, composed as its own short sentence
   immediately after part 5 and naming the same member(s). Nothing else in
   the prompt says how large the face should be: ``camera`` (part 3) is free
   text in a trailing subordinate clause, and #97 measured the word "close"
   there delivering face fractions from 0.0000 to 0.3561 across 39 chunks
   authored with it. ``None`` composes nothing, which is every chunk of
   every run authored before this field existed.
7. **The literal lyric line** -- phrased for lip-sync/contextual meaning, or
   an instrumental-passage clause when the chunk carries no lyric text.
   Grammatical number agrees with how many characters are active (singular
   "the character is..." for one, plural "the characters are..." for more
   than one) -- this is the only change multiple active characters make to
   part 7, which otherwise stays exactly what it always was: the sole
   authority on whether anyone is singing (see the rule below).
8. **The avoid list** (issue #73) -- ``config.avoid`` is *not* composed
   into a prompt. It was for exactly one render, and it put a climbing
   harness on a character who had none. H3 has one prompt input and no
   negative-conditioning channel, so a prohibition can only add its own
   nouns to the only channel there is. See ``RunConfig.avoid``.

"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

from music_video_maker.config import RunConfig
from music_video_maker.contracts import AudioChunk, CastMember, ExpandedPrompt

logger = logging.getLogger(__name__)

_INSTRUMENTAL_CLAUSE_SINGULAR = (
    "Instrumental passage: the character stays silent throughout this shot"
)
_INSTRUMENTAL_CLAUSE_PLURAL = (
    "Instrumental passage: the characters stay silent throughout this shot"
)
_WORDLESS_CLAUSE_SINGULAR = (
    "Wordless passage: the character stays silent throughout this shot"
)
_WORDLESS_CLAUSE_PLURAL = (
    "Wordless passage: the characters stay silent throughout this shot"
)
"""Issue #66: the same clause for a spoken timeline, where "instrumental" is
a false description -- a prologue has no instruments to be a passage of. The
positive-statement shape is #73's and is kept exactly: it says what IS true
("stays silent"), never what must not happen, because
``MiniMaxH3ReferenceToVideo`` has one prompt input into a single
``BasicGuider`` and no negative-conditioning channel for a prohibition to
live in."""
"""Issue #73, in the most-composed prohibition in this codebase.

This read ``"the character performs silently, no lyric to sing"`` until
2026-08-18, and it is composed into every instrumental chunk -- 39 of 80 on
"Deathless". ``MiniMaxH3ReferenceToVideo`` exposes exactly one ``prompt``
input into a single ``BasicGuider``, so there is no negative-conditioning
channel for a prohibition to live in: it cannot subtract, and the tokens
actually reaching the model were *lyric* and *sing*. Measured consequence, from
a viewer on the v7 render: Jan mouthing words with no audio at 3:14, 7:11 and
8:27, and "his lips never stop moving after 3:49". Same shape as the ``avoid``
list (#73) and ``"never holding anything"`` in ``role``.

:func:`_present_clause` below had already learned this -- read its docstring,
which says in as many words that it chose "silent" over "not singing". This
constant simply never got the same fix, which is what a prohibition looks like
when it has stopped announcing itself.

**Why this does not say "mouth closed".** That is the obvious positive
phrasing and it is a trap: #74 measured that naming facial anatomy puts a
camera on it (100% face presence for
``"mouth set hard, eyes tired"`` against 83/0/33% for manner-only phrasing).
An instrumental chunk is very often an authored landscape, so buying this fix
with "mouth closed" would silently drag 39 wide shots into close-ups -- paying
for #73 with #74, which is exactly the mistake made on ``cast.Jan.appearance``
the same week.

**Unverified, deliberately.** #73 justifies *removing* the prohibition: that
much is measured. Whether "stays silent" is *sufficient* to still the mouth is
a hypothesis, and it needs a render to settle. It is a single-variable change
against the v7 corpus, so the A/B is: render with this text, sample the
instrumental chunks a viewer named (30, 66, 78) and check whether the mouth
moves. Record the result here either way."""


FRAMING_LEVELS: tuple[str, ...] = ("face", "close", "medium", "wide")
"""``ShotPlanEntry.framing``'s closed, **ordinal** vocabulary (issue #97),
tightest first. An ordinal, never a free-text phrase and never a number --
the same choice ``lyric_literalness`` (#67) made, and for the reason #97
measured: free text is what the existing ``camera`` field already is, and
it does not control this.

Issue #97's measurement: of 39 voiced "Deathless" chunks authored ``close``
or ``medium close`` in ``camera``, the delivered largest-face fraction runs
from **0.0000 to 0.3561**. Chunks 20 and 58 both say "close on her face" and
render at 0.0120 and 0.0460. The camera word spans the entire range, so the
authoring layer has no lever on delivered face size at all -- and #97's own
finding is that face size, interacting with #79's leading vocal offset, is
what decides whether a desync is *visible* (n=7, no overlap: the noticed
group's faces are 0.0778-0.2101, the unnoticed group's 0.0120-0.0474).

Why an ordinal with fixed clause text rather than a better ``camera``
phrase: ``camera`` composes as a *trailing subordinate clause* on the shot
sentence (:func:`_apply_camera_clause`), and
``docs/deathless-render-corpus.md`` Part 4 tested "does the camera clause
name the face" across all 41 voiced chunks and it came out **backwards**
(named 50.8% face presence, not-named 59.8%). The mechanism that did measure
is #74's: ``demeanour`` naming a mouth and eyes took three arms at identical
seeds to 100/100/100% face presence against 83/0/33% for manner-only
phrasing, and doubled face presence over the whole render -- because H3
renders the nouns it is given, and a *sentence of its own* naming facial
anatomy puts a camera on it. So this field composes like ``demeanour``
(concrete nouns, its own sentence, adjacent to the member it qualifies), not
like ``camera``.

The ``wide`` level deliberately names no facial anatomy at all, for the
mirror of the same reason -- see :data:`_FRAMING_CLAUSES`.

**Unverified on pixels, deliberately.** That this composes correctly is not
evidence H3 honours it; #89's ``voiced_by`` is the precedent (the mechanism
ships, the claim does not). The A/B that would settle it is in issue #97's
own thread: three chunks, identical seeds, one config line different."""

_FRAMING_CLAUSES: dict[str, tuple[str, str]] = {
    "face": (
        "{who}'s face fills the frame, eyes and mouth large and sharp",
        "{who}'s faces fill the frame, eyes and mouths large and sharp",
    ),
    "close": (
        "{who} is framed head and shoulders, the face taking up most of the frame",
        "{who} are framed head and shoulders, the faces taking up most of the frame",
    ),
    "medium": (
        "{who} is framed from the waist up, the face clearly legible",
        "{who} are framed from the waist up, the faces clearly legible",
    ),
    "wide": (
        "{who} is a small figure far from camera in a wide frame",
        "{who} are small figures far from camera in a wide frame",
    ),
}
"""The clause each :data:`FRAMING_LEVELS` value composes, singular and plural.

Three properties, each one a measured lesson rather than a style preference:

* **Concrete nouns, naming the anatomy the tight levels want in frame**
  ("eyes and mouth large and sharp") -- #74's measured mechanism, used on
  purpose here instead of as the side effect it was when a ``demeanour``
  string silently re-framed 80 authored landscape shots.
* **``wide`` names no face, no eyes and no mouth.** Saying "the face too far
  away to read" would name exactly the nouns the level exists to keep out of
  frame, which is #73's finding (``avoid``'s climbing-gear clause rendered a
  harness on a chunk with no climbing in it; ``MiniMaxH3ReferenceToVideo``
  has one ``prompt`` input into a single ``BasicGuider``, so there is no
  negative-conditioning channel for "not this" to land in). It says what IS
  true -- a small figure, far from camera, a wide frame.
* **An endpoint, never a displacement.** "Framed head and shoulders" is a
  state; "tighter than the last shot" would be a displacement, and the
  chained I2V path applies every per-chunk instruction to its own previous
  output (#44/#46/#47). Asking what this does on its fifth chained
  application: nothing accumulates, because each level names where the frame
  IS, not how it should move. That is also why this clause is **not**
  stripped on the chained variant, exactly like ``camera``, ``location`` and
  ``conditions``: it is about the frame, not about identity.

Short on purpose, too: the 2026-08-22 location-tag A/B measured that the arm
which *replaced* a clause (79 -> 86 characters) beat the arm that *added* to
it (79 -> 114) on every axis, a clause long enough to out-compete the shot
line having replaced the shot outright."""


class UnknownCastMemberError(ValueError):
    """Raised when a chunk names an active character absent from the cast dictionary.

    A typo'd or stale character tag must fail loudly, never quietly become
    the lead vocalist -- that would silently put the wrong face in frame.
    """


class SubjectOnVoicedChunkError(ValueError):
    """Raised when ``subject`` is passed for a chunk that has a singer
    (issue #82).

    ``ShotPlanEntry.subject`` is legal only on an instrumental chunk -- the
    singer owns the frame on a voiced one, per three separate measured
    findings (#58, #59, #60). ``shot_plan.lint_subject_on_voiced_chunk`` is
    the primary gate, refusing this at plan-load time before any GPU work;
    this is defence in depth, because ``expand_prompt`` is a public function
    in its own right and must not silently mis-compose a voiced chunk just
    because some other caller skipped the lint.
    """


def expand_prompt(
    config: RunConfig,
    chunk: AudioChunk,
    shot: str | None = None,
    subject_is_focus: bool = True,
    camera: str | None = None,
    present: Sequence[str] = (),
    subject: str | None = None,
    location: str | None = None,
    conditions: str | None = None,  # #83
    framing: str | None = None,  # #97
    spoken: bool = False,  # #66
) -> ExpandedPrompt:
    """Compose the deterministic Stage 2b prompt for one audio chunk.

    The active cast members are ``config.cast[name]`` for every ``name`` in
    ``chunk.characters``, in order (issue #33 levels 1-2 -- one name is the
    original solo case, more than one is two or more vocalists active on the
    same chunk). An empty ``chunk.characters`` falls back to
    ``[config.default_lead_vocalist]``, same as the pre-#33 single-name rule.
    Raises :class:`UnknownCastMemberError` naming the specific offending name
    if any entry in ``chunk.characters`` is absent from ``config.cast`` --
    even when other names in the same tuple resolve fine, because a typo must
    never quietly become "just the members we recognised".

    ``shot`` is this chunk's authored direction from the shot plan (see
    :mod:`music_video_maker.shot_plan`). When given it takes the place of
    ``config.narrative_concept`` -- and only that; the global style, the
    active character(s) and the lyric line are still composed around it. When
    ``None`` the global concept is used, which is every chunk in a run with
    no shot plan.

    ``present`` (issue #59) is this chunk's on-screen-but-not-singing cast,
    from ``ShotPlanEntry.present``. Those members contribute their name, role
    and appearance to a clause of their own and their reference photos to
    ``image_refs``, but never the lyric: ``chunk.characters`` remains the
    sole authority on who is *audible*, and ``ExpandedPrompt.characters``
    still reports only the singers. A name that is already singing this chunk
    is dropped rather than composed twice. Empty (the default) composes
    byte-identically to the pre-#59 prompt.

    ``camera`` (issue #53) is this chunk's authored camera direction, from
    ``ShotPlanEntry.camera``. It is independent of ``shot``: passing one
    without the other is fine, and ``camera`` still composes even when
    ``shot`` is ``None`` and the concept falls back to
    ``config.narrative_concept``. See :func:`_apply_camera_clause` for why it
    is appended to that sentence rather than composed as its own.

    ``subject`` (issue #82) is this chunk's authored focus member, from
    ``ShotPlanEntry.subject`` -- whose shot this IS, as opposed to ``present``
    (who is merely on screen). ``None`` (the default) composes
    byte-identically to the pre-#82 prompt: the active member stays whichever
    ``chunk.characters`` names, or ``config.default_lead_vocalist`` on an
    empty (instrumental) chunk. When set, that fallback is replaced by
    ``config.cast[subject]`` everywhere it would otherwise apply -- the focus
    clause, :attr:`~music_video_maker.contracts.ExpandedPrompt.characters`,
    ``image_ref`` and ``image_refs`` -- and a name also listed in ``present``
    is dropped from it (the focus member is not also a silent bystander,
    same rule a singing name already follows). Raises
    :class:`SubjectOnVoicedChunkError` if ``chunk.characters`` is non-empty
    (a voiced chunk's singer owns the frame -- see the shot-plan lint that is
    the primary gate for this) and :class:`UnknownCastMemberError` if
    ``subject`` is not in ``config.cast``.

    ``location`` is this chunk's authored place tag, from
    ``ShotPlanEntry.location`` (issue #78, rendered since the "Deathless"
    nuclear-glow finding). It narrows ``_setting_clause``'s "Location
    continuity" sentence to this chunk's own place when set, and is
    substituted for ``config.setting`` in that sentence rather than composed
    alongside it -- a run whose ``setting`` describes an event that has since
    changed (a detonation, an emptied planet) would otherwise still name that
    event's nouns in every later chunk's prompt, and #73/#74 measured that H3
    renders whatever noun it is given regardless of the framing placed
    around it, so a second, qualifying sentence cannot retract the first.
    ``None`` (the default -- every pre-#78-render caller, and any chunk a
    plan simply never tagged) falls straight through to ``config.setting``,
    composing byte-identically to before this parameter existed.

    ``conditions`` (issue #83) is this chunk's authored world-state tag,
    from ``ShotPlanEntry.conditions`` -- what the world looks like right
    now (weather, light, the aftermath of an event already shown), as
    opposed to ``location``'s claim about where the camera stands. Composed
    as its own sentence by :func:`_conditions_clause`, immediately after
    ``_setting_clause``'s "Location continuity" sentence, in both the base
    and chained variants. ``None`` (the default -- every caller before this
    parameter existed, and any chunk a plan never tagged) composes nothing,
    byte-identically to before this parameter existed; unlike ``location``
    there is no whole-video fallback field it substitutes for.

    ``framing`` (issue #97) is this chunk's authored framing intent, from
    ``ShotPlanEntry.framing`` -- one of :data:`FRAMING_LEVELS`. It composes
    as its own short sentence naming the focus member(s), immediately after
    the character clause, and it is the only field in the prompt that says
    anything about delivered face size: ``camera`` is free text composed as
    a trailing subordinate clause, and #97 measured that the word "close"
    there spans delivered face fractions from 0.0000 to 0.3561. ``None``
    (the default -- every caller before this parameter existed, and every
    chunk a plan never tagged) composes nothing at all, byte-identically to
    before it existed; there is no whole-video fallback field for it to
    substitute for and no fabricated default. Raises :class:`ValueError`
    naming the vocabulary if it is not one of :data:`FRAMING_LEVELS` -- the
    shot-plan loader is the primary gate, this is defence in depth for the
    same reason :class:`SubjectOnVoicedChunkError` is.
    ``spoken`` (issue #66) says this chunk belongs to a prologue/epilogue
    timeline, whose audio is dialogue. It changes exactly one clause -- the
    lyric clause becomes "actively speaking the line" -- and is passed by
    ``cli`` from the timeline, never inferred from the text, because a
    segment whose script happens to be sung is still a segment. ``False``
    (the default, and every song chunk) composes byte-identically to before
    this parameter existed.

    Passing the text in rather than looking it up keeps this module free of
    file I/O and keeps it a pure function of its arguments -- resolution
    (including the drift check) happens once, upstream, in ``cli``.
    """
    members = _resolve_active_members(config, chunk, subject)
    present_members = _resolve_present_members(config, chunk, present, members)
    _warn_on_shared_reference_photo(chunk, members, present_members)
    image_refs = tuple(member.image for member in (*members, *present_members))
    if config.prompt_format == "structured":
        # Issue #99. No chained variant: config refuses structured alongside
        # i2v_continuity, because the grammar names <Picture k> for photos the
        # chained graph never receives.
        return ExpandedPrompt(
            chunk_id=chunk.chunk_id,
            prompt=_compose_structured_prompt(
                config,
                members,
                chunk,
                shot,
                subject_is_focus,
                camera=camera,
                present=present_members,
                location=location,
                conditions=conditions,
                framing=framing,
                spoken=spoken,
            ),
            chained_prompt=None,
            image_ref=members[0].image,
            image_refs=image_refs,
            characters=tuple(member.name for member in members),
            present_cast=tuple(member.name for member in present_members),
        )
    prompt = _compose_prompt(
        config,
        members,
        chunk,
        shot,
        subject_is_focus,
        camera=camera,
        present=present_members,
        location=location,
        conditions=conditions,  # #83
        framing=framing,  # #97
        spoken=spoken,  # #66
    )
    # Issue #46: the chained I2V path has no reference photo, so the seed
    # frame (the predecessor's own output) is already the output of the
    # appearance clause -- restating it applies it a second time. Same
    # composition function, appearance omitted, so the two variants cannot
    # drift out of step with each other. Camera direction is about framing,
    # not identity, so it stays on the chained variant unchanged -- and so
    # does location, for the same reason: it is about place, not identity.
    # Conditions are about the world too, for the same reason (#83).
    chained_prompt = _compose_prompt(
        config,
        members,
        chunk,
        shot,
        subject_is_focus,
        include_appearance=False,
        camera=camera,
        present=present_members,
        location=location,
        conditions=conditions,  # #83
        # Issue #97: framing is about the frame, not identity -- kept on the
        # chained variant for the same reason camera/location/conditions are,
        # and safe to repeat because every level states an endpoint rather
        # than a displacement (see _FRAMING_CLAUSES).
        framing=framing,  # #97
        spoken=spoken,  # #66
    )

    logger.debug(
        "expanded prompt for chunk_id=%s characters=%s prompt_len=%d chained_prompt_len=%d",
        chunk.chunk_id,
        tuple(member.name for member in members),
        len(prompt),
        len(chained_prompt),
    )

    return ExpandedPrompt(
        chunk_id=chunk.chunk_id,
        prompt=prompt,
        chained_prompt=chained_prompt,
        image_ref=members[0].image,
        image_refs=image_refs,
        characters=tuple(member.name for member in members),
        present_cast=tuple(member.name for member in present_members),
    )


def _resolve_active_members(
    config: RunConfig, chunk: AudioChunk, subject: str | None = None
) -> tuple[CastMember, ...]:
    """Resolve the active (focus) cast member(s) for this chunk.

    ``subject`` (issue #82) is checked first and, when given, replaces the
    entire pre-#82 resolution: it stands in for ``default_lead_vocalist`` on
    what must be an instrumental chunk (``chunk.characters`` empty), never
    alongside a singer -- see :class:`SubjectOnVoicedChunkError`. Leaving it
    ``None`` (the default) runs the original resolution unchanged, which is
    what keeps every pre-#82 caller byte-identical."""
    if subject is not None:
        if chunk.characters:
            logger.error(
                "chunk_id=%s sets subject=%r but has singer(s) %s -- the singer owns the "
                "frame on a voiced chunk (issues #58, #59, #60); `subject` is legal only "
                "on an instrumental chunk",
                chunk.chunk_id,
                subject,
                chunk.characters,
            )
            raise SubjectOnVoicedChunkError(
                f"chunk {chunk.chunk_id} sets subject={subject!r} but has singer(s) "
                f"{chunk.characters}; `subject` is legal only on an instrumental chunk -- "
                "the singer owns the frame on a voiced chunk (issues #58, #59, #60)"
            )
        try:
            return (config.cast[subject],)
        except KeyError:
            logger.error(
                "chunk_id=%s sets subject=%r, which is not in the known cast (known cast: "
                "%s)",
                chunk.chunk_id,
                subject,
                sorted(config.cast),
            )
            raise UnknownCastMemberError(
                f"chunk {chunk.chunk_id} sets subject={subject!r}, which is not a known "
                f"cast character; known cast members: {sorted(config.cast)}"
            ) from None

    names = chunk.characters or (config.default_lead_vocalist,)
    members = []
    for name in names:
        try:
            members.append(config.cast[name])
        except KeyError:
            logger.error(
                "chunk_id=%s references unknown cast character %r (known cast: %s)",
                chunk.chunk_id,
                name,
                sorted(config.cast),
            )
            raise UnknownCastMemberError(
                f"chunk {chunk.chunk_id} references unknown cast character {name!r}; "
                f"known cast members: {sorted(config.cast)}"
            ) from None
    return tuple(members)


def _resolve_present_members(
    config: RunConfig,
    chunk: AudioChunk,
    present: Sequence[str],
    active: tuple[CastMember, ...],
) -> tuple[CastMember, ...]:
    """Resolve ``ShotPlanEntry.present`` names to cast members (issue #59).

    Anyone already singing this chunk is dropped: naming Jan in ``present``
    on a chunk he also sings is a reasonable thing for an author to write,
    and it must not compose him twice or stage his photo twice. An unknown
    name raises, exactly as a singing name does -- see
    :func:`_resolve_active_members`."""
    singing = {member.name for member in active}
    members = []
    for name in present:
        if name in singing:
            continue
        try:
            member = config.cast[name]
        except KeyError:
            logger.error(
                "chunk_id=%s lists unknown cast character %r as present in shot "
                "(known cast: %s)",
                chunk.chunk_id,
                name,
                sorted(config.cast),
            )
            raise UnknownCastMemberError(
                f"chunk {chunk.chunk_id} lists unknown cast character {name!r} as present "
                f"in shot; known cast members: {sorted(config.cast)}"
            ) from None
        if member not in members:
            members.append(member)
    return tuple(members)


def _warn_on_shared_reference_photo(
    chunk: AudioChunk,
    active: tuple[CastMember, ...],
    present: tuple[CastMember, ...],
) -> None:
    """Warn -- never raise, never change what composes -- when this chunk
    stages two *different* cast entries against the same reference photo
    (issue #89).

    The base H3 path (``MiniMaxH3ReferenceToVideo``) conditions on a
    reference image per staged member. A ``voiced_by`` character with no
    photo of its own inherits its performer's (see ``config.py``), which is
    exactly right when that character is the only one in the shot -- but if
    the performer is *also* staged, via ``present`` or as another active
    member, the graph is asked to condition on one photograph for two
    different identities at once. That is the same contradiction #82 measured
    H3 resolving by morphing one character into the other mid-chunk, deliberately
    introduced this time by a shared image rather than a config fallback.

    This never blocks a render: a false positive here costs a log line, and
    the design's own verification plan (``docs/design-voiced-as.md``) is what
    settles whether the combination is actually safe to render, not a
    refusal at prompt-composition time.
    """
    seen: dict[Path, str] = {}
    for member in (*active, *present):
        prior = seen.get(member.image)
        if prior is not None and prior != member.name:
            logger.warning(
                "chunk_id=%s stages %r and %r against the same reference photo "
                "%s -- the graph will condition on one photograph for two "
                "different characters (issue #89)",
                chunk.chunk_id,
                prior,
                member.name,
                member.image,
            )
        seen.setdefault(member.image, member.name)


def _present_clause(
    present: tuple[CastMember, ...],
    include_appearance: bool = True,
) -> str | None:
    """Name, role and appearance for everyone on screen who is not singing
    (issue #59), as a single shared clause.

    Says "silent" positively rather than "not singing": this module's hardest
    lesson is that a *character-attached* instruction beats the global lyric
    clause (it is what made a performer sing through every instrumental), so
    the vocal state of a present member has to be attached to that member,
    and a negation is the weaker way to say it.

    ``config.global_appearance`` is whole-cast and is already composed once
    in the character clause, so it is not repeated here -- the same reasoning
    :func:`_multi_character_clause` applies to its own members. No
    ``RunConfig`` is needed here at all: everything this function composes is
    a plain ``CastMember`` attribute.

    ``include_appearance=False`` is issue #46's chained-path switch, and it
    applies to everyone in frame, not just the lead: on the chained path
    there is no photo for anybody, so a present member's appearance would
    compound against the model's own previous output just as the lead's did.
    """
    if not present:
        return None
    descriptors = tuple(_member_descriptor(member, include_appearance) for member in present)
    return f"Also in shot, silent: {_join_member_list(descriptors)}"


def _compose_prompt(
    config: RunConfig,
    members: tuple[CastMember, ...],
    chunk: AudioChunk,
    shot: str | None = None,
    subject_is_focus: bool = True,
    include_appearance: bool = True,
    camera: str | None = None,
    present: tuple[CastMember, ...] = (),
    location: str | None = None,
    conditions: str | None = None,  # #83
    framing: str | None = None,  # #97
    spoken: bool = False,  # #66
) -> str:
    character_clause = _character_clause(config, members, subject_is_focus, include_appearance)
    lyric_clause = _lyric_clause(
        chunk.text, len(members), singers=members if present else (), spoken=spoken
    )
    concept = shot if shot and shot.strip() else config.narrative_concept
    concept = _apply_camera_clause(concept, camera)
    parts = (
        # Issue #62: the adapter's trigger word, first and bare. A trigger is
        # a tag, not a statement -- giving it a sentence would put it in the
        # grammatical subject slot the shot line needs.
        config.lora_trigger if config.lora else None,
        config.global_style,
        config.cinematography,
        concept,
        None if subject_is_focus else REFOCUS_SENTENCE,
        _setting_clause(config.setting, location),
        _conditions_clause(conditions),  # #83
        character_clause,
        # Issue #97: immediately after the clause that names the focus
        # member(s), because this sentence's subject IS one of those names --
        # the same adjacency `demeanour` gets, which is the only framing
        # lever this project has actually measured.
        _framing_clause(members, framing),  # #97
        _present_clause(present, include_appearance),
        lyric_clause,
        *_counterpoint_clauses(chunk),
        # Issue #73: `config.avoid` is deliberately NOT composed here. It was,
        # for exactly one render, and it manufactured what it forbids -- see
        # `RunConfig.avoid`'s docstring for the measurement.
    )
    return _join_sentences(parts)


STRUCTURED_TASK_PREFIX = "[reference generation + audio reuse]"
"""Issue #99: the guide's ``summary`` task-type prefix for this project's one
graph. ``reference generation`` -- the cast photo guides a character without
being a concrete frame (so it is NOT ``keyframe completion``, and the guide
says such a picture gets no standalone ``<Picture N>`` line of its own); and
``audio reuse`` -- the chunk's own excerpt of the master is the complete
soundtrack, copied, not merely referenced."""

_AUDIO_RETENTION = (
    "<Audio 1>: fully_copy - <Audio 1> is reused 1:1 as the target video's complete "
    "final audio track"
)
"""The guide's own example line for ``fully_copy``, verbatim. This is the
routing declaration #99 is about: a prose prompt never says what the
conditioning audio is for."""


def _compose_structured_prompt(
    config: RunConfig,
    members: tuple[CastMember, ...],
    chunk: AudioChunk,
    shot: str | None = None,
    subject_is_focus: bool = True,
    *,
    camera: str | None = None,
    present: tuple[CastMember, ...] = (),
    location: str | None = None,
    conditions: str | None = None,
    framing: str | None = None,
    spoken: bool = False,
) -> str:
    """Issue #99: the same chunk, composed in MiniMax's full-reference grammar
    (``docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md`` in the MiniMax-H3 repo,
    read 2026-10-05, sha256 1e574f35...).

    **Format, not content.** Every sentence :func:`_compose_prompt` would
    compose appears here verbatim, except the lyric clause, which becomes the
    guide's ``<Subject k> (Sk) sings, <d>[Language] ...</d>`` -- that
    rewrite *is* the format under test. Nothing is added that the prose path
    does not say: no "mouth closed" on an instrumental chunk (#74 measured
    that naming anatomy pulls the camera in, which is why prose never says it),
    no invented ambience. What the grammar adds is only its scaffolding and
    the declarations it exists to carry:

    * ``subject_definitions`` binds ``<Subject k>`` to the k-th staged photo
      as ``<Picture k>``, in ``image_refs`` order (singers, then present
      cast), which is the order ``ref_images.ref_image_0..N`` is wired in.
      The guide cites a character-only picture *inside* the subject's
      definition rather than giving it a line of its own.
    * ``retention_analysis`` marks each subject ``fully_preserved`` and the
      audio ``fully_copy``. No ``(Sx)`` here -- the guide forbids it.
    * Singers get ``(S1)``, ``(S2)`` in order; the audio's definition reuses
      those ids, as the guide requires of a speaker-bound ``<Audio N>``.
    * ``detailed_description`` opens with the whole-video style sentences
      and then a single ``[Shot 1]`` -- one chunk is one unbroken take.

    The guide asks for 350-500 words of description; this composes what the
    prose path composes (roughly 150 on "Deathless") rather than padding it,
    because padding would be new content. Counterpoint lyrics (#33 level 3)
    keep their prose sentence unconverted -- rare, and not under test.
    """
    subjects = (*members, *present)
    singer_tags = _join_names(
        tuple(f"<Subject {i}> (S{i})" for i in range(1, len(members) + 1))
    )
    member_labels = _join_names(tuple(f"<Subject {i}>" for i in range(1, len(members) + 1)))
    text = chunk.text.strip() if chunk.text else ""
    plural = len(members) > 1

    definitions = [
        f"<Subject {k}> is {member.name} in <Picture {k}>, {member.role.strip().rstrip('.')}."
        for k, member in enumerate(subjects, start=1)
    ]
    if text:
        vocal = "spoken line" if spoken else "sung vocal"
        definitions.append(
            "<Audio 1> is this shot's excerpt of the song, reused as its complete "
            f"soundtrack; its {vocal} is performed by {singer_tags}."
        )
        verb = ("speak" if plural else "speaks") if spoken else ("sing" if plural else "sings")
        summary = (
            f"{STRUCTURED_TASK_PREFIX} One continuous shot in which {member_labels} "
            f"{verb} to <Audio 1>."
        )
        said = ("say" if plural else "says") if spoken else ("sing" if plural else "sings")
        lyric = f"{singer_tags} {said}, <d>[{config.lyric_language}] {text}</d>"
        music = "The instrumental layer of <Audio 1> is reused as the audience-only score."
    else:
        passage = "a wordless passage" if spoken else "an instrumental passage"
        definitions.append(
            "<Audio 1> is this shot's excerpt of the song, reused as its complete "
            f"soundtrack; it is {passage}."
        )
        summary = (
            f"{STRUCTURED_TASK_PREFIX} One continuous shot featuring {member_labels}, "
            "set to <Audio 1>."
        )
        lyric = _lyric_clause(text, len(members), spoken=spoken)
        music = "<Audio 1> is directly reused as the complete audience-only score."
    if present:
        present_labels = _join_names(
            tuple(f"<Subject {k}>" for k in range(len(members) + 1, len(subjects) + 1))
        )
        summary += f" {present_labels} {'are' if len(present) > 1 else 'is'} also in shot."

    retention = [
        f"<Subject {k}> (appears in [Shot 1]): fully_preserved - the likeness of "
        f"{member.name} in <Picture {k}> is retained."
        for k, member in enumerate(subjects, start=1)
    ]
    retention.append(f"{_AUDIO_RETENTION}.")

    concept = shot if shot and shot.strip() else config.narrative_concept
    shot_sentences = _join_sentences(
        (
            _apply_camera_clause(concept, camera),
            None if subject_is_focus else REFOCUS_SENTENCE,
            _setting_clause(config.setting, location),
            _conditions_clause(conditions),
            _character_clause(config, members, subject_is_focus, True),
            _framing_clause(members, framing),
            _present_clause(present, True),
        )
    )
    # The lyric goes last and unpunctuated: the guide ends a <d> span with
    # the source's own punctuation, and a period after </d> would be noise.
    shot_line = f"[Shot 1] {shot_sentences}"
    trailing = (lyric, *_counterpoint_clauses(chunk))
    if text:
        shot_line += f" {lyric}"
        if len(trailing) > 1:
            shot_line += f". {_join_sentences(trailing[1:])}"
    else:
        shot_line += f" {_join_sentences(trailing)}"
    style = _join_sentences((config.global_style, config.cinematography))

    sections = (
        ("subject_definitions", "\n".join(definitions)),
        ("summary", summary),
        ("retention_analysis", "\n".join(retention)),
        ("detailed_description", f"{style}\n{shot_line}"),
        ("overall_soundscape", "N/A"),
        ("non_diegetic_music", music),
    )
    body = "\n\n".join(f"{name}:\n{content}" for name, content in sections)
    if config.lora and config.lora_trigger:
        # Issue #62: the adapter's trigger word, first and bare, as in prose.
        return f"{config.lora_trigger}\n\n{body}"
    return body


def _apply_camera_clause(concept: str, camera: str | None) -> str:
    """Append this chunk's camera direction (issue #53) to ``concept`` as a
    **trailing clause on the same sentence**, never as a sentence of its own.

    H3 renders the grammatical subject of a sentence (see
    ``docs/shot-writing-guide.md``'s "Make the effect the grammatical
    subject"), so giving camera direction its own sentence would put "camera"
    in subject position, competing with whatever the shot is actually about.
    Attaching it as a trailing clause -- ``"<concept>, camera <direction>"``,
    the same shape as a hand-written line like "she walks toward camera...,
    camera tracking backwards ahead of her" -- keeps the concept's own
    subject in the subject slot.

    ``camera`` is expected to read naturally after the word "camera" (e.g.
    ``"tracking backwards ahead of her"``), matching
    ``ShotPlanEntry.camera``'s docstring. ``None``/blank leaves ``concept``
    untouched."""
    if not camera or not camera.strip():
        return concept
    return f"{concept.strip().rstrip('.')}, camera {camera.strip().rstrip('.')}"


def _counterpoint_clauses(chunk: AudioChunk) -> tuple[str, ...]:
    """One sentence per counterpoint stream (issue #33 level 3).

    A counterpoint chunk carries two simultaneous lyric texts; saying only
    the spine's leaves the second voice as a silent extra on screen. Each
    stream gets its own transcript-style sentence, parallel in shape to
    :func:`_lyric_clause` and attributed by name, so the model knows which
    face sings which words at the same moment.
    """
    if not chunk.concurrent_texts:
        return ()
    clauses = []
    for text, voices in zip(chunk.concurrent_texts, chunk.concurrent_characters, strict=True):
        names = " and ".join(voices) if voices else "another voice"
        verb = "sing" if len(voices) > 1 else "sings"
        clauses.append(
            f"Simultaneously, over the same seconds, {names} {verb} a different "
            f"counterpoint lyric: '{text.strip()}'"
        )
    return tuple(clauses)


def _setting_clause(setting: str | None, location: str | None = None) -> str | None:
    """Compose the whole-video ``setting`` -- or this chunk's own, more
    specific ``location`` when one was authored -- as a *constraint on* the
    shot, never as a subject *of* it (issue #32, corrected after the first
    Chicago render).

    The original implementation dropped the raw setting in as its own
    declarative sentence high in the prompt. A bare noun phrase about a place
    reads as something to depict, and being both concrete and visually loaded
    it out-competed the shot's own location: chunks written for an intensive
    care corridor and a surgical observation gallery rendered as Loop
    sidewalks, with a medical cart and a mixing console standing out on the
    pavement, because the model moved the action outdoors to get the skyline
    and the elevated tracks into frame. Geography stopped drifting, which is
    what #32 asked for, but the video stopped making sense, which it did not.

    What the field is actually for: *if* a shot shows something
    location-identifying, that location is this one. It must not argue for
    showing a location at all. Hence the conditional phrasing, the explicit
    instruction not to relocate or add landmarks, and the position after the
    shot line so the shot leads and this qualifies.

    ``location`` (issue #78, rendered since the "Deathless" nuclear-glow
    finding) is **substituted** for ``setting`` in this same sentence when it
    has content, never composed as a second, additional place-naming
    sentence: ``place = location if location.strip() else setting``. A run's
    ``setting`` is one string composed unchanged into every chunk; a song
    whose world changes over its own runtime (a detonation, an emptied
    planet) has arc-locked nouns in that one string that stay true only for
    part of the video, and #73/#74 measured that H3 renders whatever noun it
    is given regardless of the framing placed around it -- so appending a
    qualifying sentence after ``setting``'s sentence could not have retracted
    those nouns; there is no negative-conditioning channel to argue with.
    Substitution instead means the conflicting noun is simply never composed
    for a chunk whose own place has been authored. The sentence's shape,
    wording and position are otherwise unchanged: still one sentence, still
    conditionally phrased, still instructs against relocating the action or
    adding landmarks, still after the shot line. ``None``/blank ``location``
    (every pre-#78-render caller, and any chunk a plan left untagged) falls
    straight through to ``setting``, composing byte-identically to before
    this parameter existed.
    """
    place = location if location and location.strip() else setting
    if not place or not place.strip():
        return None
    return (
        "Location continuity: wherever the location is identifiable it is "
        f"{place.strip().rstrip('.')}, and never anywhere else; do not relocate the "
        "action or add landmarks to establish it, this shot's own described location "
        "is what is on screen"
    )


def _framing_clause(members: tuple[CastMember, ...], framing: str | None) -> str | None:  # #97
    """Compose this chunk's authored framing intent (issue #97) as its own
    short sentence, naming the focus member(s): e.g. ``"Dianne's face fills
    the frame, eyes and mouth large and sharp"``.

    The subject of this sentence is a cast member's *name*, not "the camera"
    and not "the frame". That is the whole difference between this field and
    ``camera``: :func:`_apply_camera_clause` deliberately keeps camera
    direction out of the subject slot, and ``docs/deathless-render-corpus.md``
    Part 4 measured that naming the face inside that trailing clause does not
    predict face presence at all (it runs slightly backwards, 50.8% vs
    59.8%, n=41). What did measure is #74: a sentence of its own, attached to
    the member, naming eyes and a mouth, moved three chunks at identical
    seeds to 100/100/100% face presence.

    ``None``/blank/unknown-after-validation composes nothing -- never a
    fabricated "medium" default. An unknown value raises rather than being
    dropped: a typo'd ordinal that silently composed nothing would render the
    wrong frame with nothing in the log to show for the direction that was
    written, which is the rule ``subject``/``present`` already follow.
    """
    if not framing or not framing.strip():
        return None
    level = framing.strip().lower()
    if level not in _FRAMING_CLAUSES:
        raise ValueError(
            f"framing={framing!r} is not one of {list(FRAMING_LEVELS)}; it is an ordinal "
            "from a closed vocabulary, not free text (issue #97)"
        )
    singular, plural = _FRAMING_CLAUSES[level]
    template = singular if len(members) == 1 else plural
    return template.format(who=_join_names(tuple(member.name for member in members)))


def _join_names(names: tuple[str, ...]) -> str:
    """Join bare cast names for a clause whose grammar needs a plain list.

    Not :func:`_join_member_list`: that one forces a serial comma even at two
    items because each descriptor it joins already contains internal commas
    from the member's role. These are bare names with no internal punctuation,
    so "Dianne and Jan" is the correct reading and "Dianne, and Jan's faces"
    is not.
    """
    if len(names) <= 1:
        return names[0] if names else ""
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return ", ".join(names[:-1]) + f" and {names[-1]}"


def _conditions_clause(conditions: str | None) -> str | None:  # #83
    """Compose this chunk's authored world-state tag (issue #83) as its own
    sentence, e.g. ``"Conditions in this shot: snow, embers still rising
    from the collapsed tower"``.

    Two decisions here, both measured rather than stylistic:

    1. **Its own sentence, not folded into `_setting_clause`'s.** That
       sentence is conditional -- "wherever the location is identifiable it
       is X" -- because `location` is a claim about where the camera stands,
       and not every shot shows a recognisable place. A condition holds
       whether or not the place is identifiable: it is not raining only
       when the rain happens to be in frame. Folding it into the same
       conditional would make it as optional as the thing it is not.
    2. **Short, positive, and never a prohibition.** #73 measured that a
       prohibition manufactures what it forbids -- ``avoid = [..., "modern
       climbing equipment, ropes, harnesses or safety gear"]`` rendered a
       full harness, at an identical seed, on a chunk with no climbing in
       it at all, because ``MiniMaxH3ReferenceToVideo`` has no
       negative-conditioning channel for "not this" to land in. And the
       2026-08-22 location-tag A/B measured that a longer clause competes
       with the shot line for the frame: the arm that *replaced* a
       do-nothing sky clause (79 -> 86 characters) beat the arm that
       *added* to it (79 -> 114) on every axis, including a regression
       control the longer arm alone disturbed. So this clause says only
       what IS true, and says it in as few words as the caller gave it --
       no editorialising, no "do not" ever added here.

    ``None``/blank composes nothing -- never a fabricated "clear" or
    "unremarkable" default, the same convention every optional prompt
    component in this module follows."""
    if not conditions or not conditions.strip():
        return None
    return f"Conditions in this shot: {conditions.strip().rstrip('.')}"


REFOCUS_SENTENCE = (
    "What this shot is about is the action described above, not the performer"
)
"""Issue #26. Its own sentence, deliberately, rather than more subordinate
clause on the character text: the phrase it counteracts sits mid-clause with
appearance text after it, and a first attempt that matched only at the end of
the string silently did nothing -- a prompt that reads as applied and never
reaches the model."""

_NOT_THE_SUBJECT = {
    "is the focus of this shot": "is present in this shot but is not its subject",
    "are the focus of this shot": "are present in this shot but are not its subject",
}


def _refocus_on_the_action(clause: str) -> str:
    """Say the performer is present without saying the shot is about them.

    A consequence beat -- a flatlining monitor, a burning printer -- had the
    shot line saying the consequence was the beat while the character clause
    said the performer was the focus. Across four renders the
    character-attached instruction won and the consequence was dropped or
    relegated. Same shape as the bug that made a performer sing through every
    instrumental: per-chunk state asserted globally.

    The performer stays named, described and in frame; only which of the two
    the prompt calls the subject changes. Adds no framing ("at the edge of
    frame") on purpose -- where they stand is the shot line's business, and
    this module must not smuggle staging into character text.
    """
    for assertion, replacement in _NOT_THE_SUBJECT.items():
        if assertion in clause:
            return clause.replace(assertion, replacement, 1)
    return clause


def _character_clause(
    config: RunConfig,
    members: tuple[CastMember, ...],
    subject_is_focus: bool = True,
    include_appearance: bool = True,
) -> str:
    """Name + role + appearance, attached to the active character(s) (issue
    #31, widened by #33). One member composes exactly as before -- this
    branch is untouched so the solo case stays byte-identical. More than one
    member composes as a single shared clause (never one clause per person)
    via :func:`_multi_character_clause`.

    ``include_appearance`` is issue #46's chained-path switch: ``False`` omits
    both ``CastMember.appearance`` and ``config.global_appearance`` while
    leaving name and role untouched -- see the module docstring's "Chained
    I2V prompt variant" section for why."""
    base = (
        _single_character_clause(config, members[0], include_appearance)
        if len(members) == 1
        else _multi_character_clause(config, members, include_appearance)
    )
    return base if subject_is_focus else _refocus_on_the_action(base)


def _single_character_clause(
    config: RunConfig, member: CastMember, include_appearance: bool = True
) -> str:
    """Appearance and demeanour ride in the same clause as the role rather
    than as their own sentences: each is a different *kind* of statement than
    "who this character is", but each is still a statement about this same
    character, not the scene or the shot.

    ``include_appearance=False`` (issue #46) skips the appearance fragment
    entirely -- the chained path has no photo for it to describe, and the
    seed frame already embodies whatever it would have said. Demeanour is
    NOT gated by this flag (issue #74): it is behavioural direction, the same
    kind of statement as ``role``, not a photo description, and it is safe to
    restate every chunk because it is required to be phrased as an endpoint
    -- see the module docstring's "Demeanour is deliberately NOT gated"
    paragraph."""
    base = f"{member.name}, {member.role}, is the focus of this shot"
    fragments = []
    if include_appearance:
        appearance = _appearance_text(config, member)
        if appearance:
            fragments.append(appearance)
    demeanour = _demeanour_text(config, member)
    if demeanour:
        fragments.append(demeanour)
    if not fragments:
        return base
    return f"{base}, {', '.join(fragments)}"


def _appearance_text(config: RunConfig, member: CastMember) -> str | None:
    """Whole-cast direction followed by this member's own, comma-joined.

    Either or both may be ``None`` -- silence is the correct output for a
    field nobody set, never a fabricated default."""
    fragments = [
        p.strip().rstrip(".")
        for p in (config.global_appearance, member.appearance)
        if p and p.strip()
    ]
    if not fragments:
        return None
    return ", ".join(fragments)


def _demeanour_text(config: RunConfig, member: CastMember) -> str | None:
    """Whole-cast demeanour direction followed by this member's own,
    comma-joined -- the demeanour counterpart of :func:`_appearance_text`
    (issue #74). Either or both may be ``None``.

    ``member.demeanour`` is a plain ``CastMember`` attribute, matching
    ``member.appearance``'s own shape. Unlike appearance, this function is
    never skipped for the chained path; see the module docstring."""
    fragments = [
        p.strip().rstrip(".")
        for p in (config.global_demeanour, member.demeanour)
        if p and p.strip()
    ]
    if not fragments:
        return None
    return ", ".join(fragments)


def _multi_character_clause(
    config: RunConfig, members: tuple[CastMember, ...], include_appearance: bool = True
) -> str:
    """Two or more active characters, composed as one shared clause.

    Each member contributes its own ``name, role[, appearance][, demeanour]``
    fragment -- that member's *own* appearance and demeanour stay attached to
    it, never blurred into a combined block -- and the fragments are joined
    into a natural list ("A and B are the focus of this shot" / "A, B, and C
    are the focus of this shot"). ``config.global_appearance`` and
    ``config.global_demeanour`` are whole-cast, not per-member, so each is
    appended exactly once at the end of the shared clause rather than once
    per person.

    Deliberately does **not** say anything about how these characters are
    framed together (no "side by side", no "split screen") -- per #33's
    recorded decision, the transcript states who is audible, not who is
    visible or how they are staged; that is the shot plan's call and is
    already composed separately as the narrative-concept/shot part of the
    prompt.

    ``include_appearance=False`` (issue #46) strips both the per-member
    fragments' appearance text AND the trailing ``global_appearance``
    fragment -- every appearance source, not just the primary member's.
    Demeanour is unaffected by this flag (issue #74) -- see the module
    docstring."""
    descriptors = tuple(_member_descriptor(m, include_appearance) for m in members)
    clause = f"{_join_member_list(descriptors)} are the focus of this shot"
    global_fragments = []
    if include_appearance:
        global_appearance = _global_appearance_text(config)
        if global_appearance:
            global_fragments.append(global_appearance)
    global_demeanour = _global_demeanour_text(config)
    if global_demeanour:
        global_fragments.append(global_demeanour)
    if not global_fragments:
        return clause
    return f"{clause}, {', '.join(global_fragments)}"


def _member_descriptor(member: CastMember, include_appearance: bool = True) -> str:
    """This member's own ``name, role[, appearance][, demeanour]`` fragment --
    the atomic unit :func:`_multi_character_clause` (and :func:`_present_clause`)
    list out, keeping each performer's appearance and demeanour attached to
    that performer.

    ``include_appearance=False`` (issue #46) drops the appearance fragment.
    Demeanour is never dropped (issue #74) -- see the module docstring for
    why it behaves like ``role`` rather than like ``appearance`` here.
    ``member.appearance`` and ``member.demeanour`` are both plain
    ``CastMember`` attributes, so this needs no ``RunConfig`` at all."""
    base = f"{member.name}, {member.role}"
    fragments = []
    if include_appearance:
        appearance = member.appearance.strip().rstrip(".") if member.appearance else ""
        if appearance:
            fragments.append(appearance)
    demeanour = member.demeanour
    if demeanour and demeanour.strip():
        fragments.append(demeanour.strip().rstrip("."))
    if not fragments:
        return base
    return f"{base}, {', '.join(fragments)}"


def _join_member_list(descriptors: tuple[str, ...]) -> str:
    """Natural-language list join with a serial (Oxford) comma even at two
    items -- each descriptor already contains internal commas (from the
    role), so a bare " and " between two of them reads as one continuous
    list of traits rather than a boundary between two people. The comma
    before "and" disambiguates the list boundary."""
    if len(descriptors) == 1:
        return descriptors[0]
    return ", ".join(descriptors[:-1]) + f", and {descriptors[-1]}"


def _global_appearance_text(config: RunConfig) -> str | None:
    """Whole-cast appearance direction, applied once regardless of how many
    characters are active on this chunk. ``None`` when nobody set it -- never
    a fabricated default."""
    if config.global_appearance and config.global_appearance.strip():
        return config.global_appearance.strip().rstrip(".")
    return None


def _global_demeanour_text(config: RunConfig) -> str | None:
    """Whole-cast demeanour direction, applied once regardless of how many
    characters are active on this chunk -- the demeanour counterpart of
    :func:`_global_appearance_text` (issue #74). ``None`` when nobody set
    it -- never a fabricated default."""
    if config.global_demeanour and config.global_demeanour.strip():
        return config.global_demeanour.strip().rstrip(".")
    return None


def _lyric_clause(
    text: str,
    character_count: int = 1,
    singers: tuple[CastMember, ...] = (),
    *,
    spoken: bool = False,
) -> str:
    """The sole authority on whether anyone is singing (see module
    docstring). ``character_count`` only changes grammatical number --
    "the character is" vs "the characters are" -- never whether this clause
    says singing happened; that remains driven purely by whether ``text`` is
    non-empty.

    ``singers`` is passed only when somebody non-singing is also on screen
    (issue #59). "The character is actively singing" is unambiguous while the
    prompt describes one person and stops being so the moment it describes
    two, so in that case the singers are named outright. Left empty otherwise
    so the overwhelmingly common single-character prompt stays byte-identical.

    The instrumental branch deliberately does *not* name anyone: nobody is
    singing, so there is nothing to disambiguate.

    ``spoken`` (issue #66) is set for a prologue/epilogue timeline, whose
    audio is dialogue rather than a vocal. It changes the verb and the noun
    -- "speaking the line" rather than "singing the lyric" -- and nothing
    else: H3 lip-syncs whatever audio it is handed either way, so this is
    about not telling the model a sung performance is happening over speech,
    not about the sync. ``False`` (every song chunk, and every caller that
    existed before segments did) composes byte-identically to before."""
    stripped = text.strip() if text else ""
    plural = character_count > 1
    if not stripped:
        if spoken:
            return _WORDLESS_CLAUSE_PLURAL if plural else _WORDLESS_CLAUSE_SINGULAR
        return _INSTRUMENTAL_CLAUSE_PLURAL if plural else _INSTRUMENTAL_CLAUSE_SINGULAR
    action = "speaking the line" if spoken else "singing the lyric"
    if singers:
        names = _join_member_list(tuple(member.name for member in singers))
        verb = "are" if plural else "is"
        return f"{names} {verb} actively {action}: '{stripped}'"
    subject = "The characters are" if plural else "The character is"
    return f"{subject} actively {action}: '{stripped}'"


def wordless_clause(character_count: int) -> str:
    """The sentence that says the people in frame stay silent, for a shot with no line.

    The spoken path (``spokenscript``) composes the same words the spoken timeline does; no full
    stop, as with the other clauses here."""
    return _WORDLESS_CLAUSE_PLURAL if character_count > 1 else _WORDLESS_CLAUSE_SINGULAR


def _join_sentences(parts: tuple[str, ...]) -> str:
    """Join sentence fragments with '. ', normalizing trailing periods so the
    result never doubles up (e.g. 'cinematic.. Wandering')."""
    cleaned = [p.strip().rstrip(".") for p in parts if p and p.strip()]
    return ". ".join(cleaned) + "."
