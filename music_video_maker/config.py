"""Run configuration model (issue #2).

Loads the TOML file that parameterizes an end-to-end pipeline run -- master
audio, lyrics, narrative framing, the cast dictionary, ComfyUI connection
details, the workflow template, and output locations -- and validates it
fast and loudly before any stage touches it.

Schema (all paths may be absolute or relative; relative paths resolve
against the *config file's* directory, not the process cwd)::

    master_audio       = "audio/master.wav"
    lyrics_file         = "lyrics.txt"
    global_style        = "Refestramus progressive rock music video, gently comic tone"
    cinematography      = "35mm film, shallow depth of field, warm natural light"  # issue #53
    cinematography_profile = "profiles/refestramus-house-v1.toml"  # issue #55
    narrative_concept   = "Wandering through a surgery, kicking a life support plug out"
    setting             = "London, UK -- contemporary, overcast winter"   # issue #32
    global_appearance   = "everyone slim, trim and healthy looking"       # issue #31
    global_demeanour    = "nobody smiles; this is a war"                  # issue #74
    avoid               = ["bass guitar", "microphone", "stage"]          # issue #73
    default_lead_vocalist = "Dianne"
    comfyui_url         = "http://127.0.0.1:8188"     # optional, this is the default
    workflow_template   = "workflow_api.json"
    chunks_dir          = "output/chunks"
    final_video_dir     = "output/final"

    # Wave 3, all optional (defaults shown):
    watchdog_timeout_seconds = 900.0     # issue #10
    max_render_attempts      = 3         # issue #10
    retry_backoff_seconds    = 5.0       # issue #10
    min_free_disk_gb         = 20.0      # issue #10 pre-flight
    min_free_vram_gb         = 16.0      # lowest free-VRAM figure ever proven; see RunConfig
    run_state_file           = "output/chunks/run_state.json"   # issue #10
    render_width             = 864       # optional; both or neither, multiples of 32
    render_height            = 480       # biggest lever on run time -- see RunConfig
    instrumental_coverage    = true      # render the unvoiced spans too
    boundary_overrun         = false     # issue #100; cut on content, render past it
    phrase_aware_slicing     = false     # keep each sung phrase whole inside one chunk
    check_join_words         = false     # transcribe around every join; report any inside a word
    join_check_model_size    = "base"    # whisper size for that check (CPU)
    join_check_language      = "en"      # whisper language code; "" = auto-detect
    prompt_format            = "prose"   # issue #99; "structured" = H3's own grammar
    lyric_language           = "English" # issue #99; only read by "structured"
    silent_output            = false     # issue #22; no audio stream at all
    duration_tolerance_seconds = 0.05    # issue #22; only consulted when silent_output=true
    subtitles                = false     # issue #131; .srt/.vtt sidecars + soft mov_text streams
    i2v_continuity           = false     # issue #12
    i2v_workflow_template    = "workflow_i2v_api.json"          # issue #12
    resume_ignore_prompt_changes = false # issue #34; --ignore-prompt-changes overrides
    resume_require_same_stack = false    # issue #95; re-render chunks from another ComfyUI/torch

    # Which model makes the lip-synced pixels, and at what quality. See
    # music_video_maker/lipsync.py. "minimax_api" is the default and the only
    # backend a final render may use; "local_h3" (the open weights through
    # ComfyUI) is locked behind h3_authorization_file; "local_draft" waits
    # for a model to be chosen.
    lipsync_backend          = "minimax_api"   # "minimax_api" | "local_draft" | "local_h3"
    quality_tier             = "draft"         # "draft" (480P / local) | "final" (2K, API only)
    h3_authorization_file    = "license/minimax_h3_authorization.pdf"  # unlocks local_h3
    local_draft_model        = "<name>"        # required by local_draft once one is integrated

    strict_alignment         = false     # issue #35; --strict-alignment overrides
    counterpoint_placement   = "proportional"  # issue #129; or "call-and-response"
    timing_unverified_share  = 0.5       # issue #104; low-confidence share marking a chunk

    # Issue #101, optional and off. Reads the vocal stem and fills
    # AlignedSegment.characters on the lines nobody tagged; needs vocal_stem.
    diarize = false

    [diarization_speakers]               # cluster label -> cast name, authored
    SPEAKER_00 = "Dianne"                # run once with no mapping to see the table
    SPEAKER_01 = "Marcus"
    # SPEAKER_03 = "Dianne & Marcus"     # a duet-texture cluster (issue #127)

    # Issue #39, optional. A file in ComfyUI's own models/text_encoders/ on the
    # render host -- NOT a local path. Unset = whatever the template names.
    text_encoder = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"

    [cast.Dianne]
    role  = "Lead Vocalist, smiling constantly, oblivious"
    image = "cast/dianne_ref_01.jpg"
    appearance = "looking a few years younger, softly lit"   # optional, issue #31
    demeanour  = "grave and unsmiling, exhausted"             # optional, issue #74

    [cast.Rex]
    role  = "Drummer, background, never sings"
    image = "cast/rex_ref.jpg"

    [hardware]
    name = "RTX 4090"
    vram_gb = 24.0
    min_chunk_seconds = 4.0      # optional, defaults per contracts.HardwareProfile
    max_chunk_seconds = 15.0     # optional
    recommended_nodes = ["SageAttention"]   # optional

    # Issue #66, optional and repeatable: a second timeline around the song.
    # The song itself stays exactly where it is (master_audio / lyrics_file).
    # NOTE, as with [hardware] and [[alignment_override]]: TOML binds a bare
    # key to whichever table precedes it, so every top-level setting must be
    # written ABOVE the first table. The key set here is closed, so a
    # misplaced one is a loud failure naming the key rather than a silent
    # reassignment.
    [[segment]]
    name      = "prologue"
    position  = "before"                  # optional; "before" (default) or "after"
    audio     = "audio/prologue.wav"      # the recorded dialogue
    script    = "prologue.txt"            # lyrics-format text for that recording
    shot_plan = "prologue_shot_plan.toml" # optional, authored against THIS timeline
    frames    = 141                       # optional: exactly ONE chunk of this length (#111)

A cast member is not required to ever be the active vocalist -- background
members (e.g. a drummer who appears in shots but never sings) are simply
entries in ``cast`` that are never ``default_lead_vocalist`` and never named
as a chunk's active character downstream. Nothing here requires every cast
entry to be "used" as a vocalist.
"""

from __future__ import annotations

import datetime
import logging
import os
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import fields as dc_fields
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import NoReturn
from urllib.parse import urlparse

from music_video_maker import transcript_witness
from music_video_maker.alignment_quality import TIMING_UNVERIFIED_SHARE
from music_video_maker.assembly import DEFAULT_DURATION_TOLERANCE_SECONDS
from music_video_maker.contracts import AlignmentOverride, CastMember, CastOrigin, HardwareProfile
from music_video_maker.faces import (
    DEFAULT_MIN_FACE_FRACTION,
    DEFAULT_MIN_FACE_SIMILARITY,
    RECOGNITION_MODEL_SHA256,
    RECOGNITION_MODEL_SOURCE,
    resolve_recognition_model_path,
)
from music_video_maker.lipsync import LipSyncError, LipSyncSettings, validate_settings
from music_video_maker.profiles import LOOK_FIELDS as PROFILE_LOOK_FIELDS
from music_video_maker.profiles import Profile, ProfileError, load_profile, resolve_look
from music_video_maker.timelines import Segment, TimelineError, build_segments

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

logger = logging.getLogger(__name__)

MAX_NOISE_SEED = 0xFFFFFFFFFFFFFFFF
"""``RandomNoise.noise_seed``'s upper bound in ComfyUI (issue #38). Mirrors
:data:`music_video_maker.workflow_graph.MAX_NOISE_SEED` (a test asserts the
two stay equal) -- config must not import the mutator just for a constant."""

DEFAULT_COMFYUI_URL = "http://127.0.0.1:8188"
"""Co-located default (issue #50): the orchestrator and ComfyUI on the same
host, no network hop required. A remote ComfyUI host -- e.g. reached over
Tailscale, never a raw LAN IP -- is a config override, not the assumption."""

COUNTERPOINT_PLACEMENTS = ("proportional", "call-and-response")
"""Issue #129. Mirrors ``alignment.COUNTERPOINT_PLACEMENTS`` (config does not import the
aligner); a test pins the two together."""

ALIGNMENT_MODEL_SIZES = frozenset(
    {
        "tiny", "tiny.en",
        "base", "base.en",
        "small", "small.en",
        "medium", "medium.en",
        "large", "large-v1", "large-v2", "large-v3", "large-v3-turbo", "turbo",
    }
)
"""Whisper model names stable-ts will load. Validated at config load time
because the alternative is a stack trace from inside stable-ts *after* the
weights download, which on a first run is several minutes in."""

DEFAULT_ALIGNMENT_MODEL_SIZE = "base"
"""Mirrors :data:`music_video_maker.alignment.DEFAULT_MODEL_SIZE` (a test
asserts the two stay equal) -- config must not import the alignment module
just for a constant, the same rule :data:`MAX_NOISE_SEED` follows.

"base" and not the better-measured "small" on purpose: this key exists so a
run can *choose*, and changing the default would silently re-cut the timeline
of every config already committed."""

LYRIC_LITERALNESS_BANDS: tuple[str, ...] = ("free", "thematic", "literal")
"""Issue #67: how closely this video illustrates its lyrics, as an ORDERED
ordinal set rather than a number.

``lyric_literalness = 0.37`` implies a resolution no model can act on and
invites tuning a value with no measurable effect. Three bands with
documented, distinguishable meanings can each be *acted* on -- see
:attr:`RunConfig.lyric_literalness`. Ordered free -> literal because callers
compare position: the shot-vs-lyric lint (#37) is silenced at one end and
promoted to the error tier at the other, and a web UI's 0-100 slider (#36)
maps onto these three, not the other way round."""

DEFAULT_LYRIC_LITERALNESS = "thematic"
"""Today's implicit behaviour, made explicit and chosen rather than inherited
-- so every config committed before this field existed means exactly what it
meant before (issue #67)."""

PROMPT_FORMATS: tuple[str, ...] = ("prose", "structured")
"""Issue #99: which grammar ``prompting.expand_prompt`` composes. ``"prose"``
is every prompt this project has ever rendered; ``"structured"`` is MiniMax's
own full-reference grammar for H3 (six sections, a ``retention_analysis``
line per input, lyrics inside ``<d>[Language] ...</d>``). See
:attr:`RunConfig.prompt_format`."""

DEFAULT_PROMPT_FORMAT = "prose"

DEFAULT_LYRIC_LANGUAGE = "English"

_PATH_FIELDS = ("master_audio", "lyrics_file", "workflow_template", "chunks_dir", "final_video_dir")
_SCALAR_FIELDS = ("global_style", "narrative_concept", "default_lead_vocalist")


class ConfigError(Exception):
    """Raised when a run config file fails to parse or validate."""


@dataclass(frozen=True)
class RunConfig:
    """Fully resolved and validated parameterization of one pipeline run."""

    master_audio: Path
    lyrics_file: Path
    global_style: str
    narrative_concept: str
    cast: dict[str, CastMember]
    default_lead_vocalist: str
    comfyui_url: str
    workflow_template: Path
    chunks_dir: Path
    final_video_dir: Path
    hardware: HardwareProfile

    # -- Wave 3 seams. All optional with defaults, so configs written before
    #    Wave 3 keep loading unchanged. ----------------------------------- #

    watchdog_timeout_seconds: float = 900.0
    """Issue #10: no ``progress``/``executing`` WebSocket signal within this
    window means the backend is assumed dead and recovery begins."""

    max_render_attempts: int = 3
    """Issue #10: total attempts per chunk, including the first. Exhausting
    them dead-letters the chunk so the run can still finish."""

    retry_backoff_seconds: float = 5.0
    """Issue #10: base backoff between render attempts."""

    min_free_disk_gb: float = 20.0
    """Issue #10 pre-flight: doris runs high-90s %% full, so a run that would
    start with less than this much free space is refused up front rather than
    hitting ENOSPC dozens of chunks in."""

    run_state_file: Path | None = None
    """Issue #10: where the resumable :class:`~contracts.RunState` is
    persisted. :func:`load_config` always resolves this (defaulting to
    ``chunks_dir/run_state.json``); it is ``None`` only on a hand-constructed
    :class:`RunConfig`."""

    prepare_report_file: Path | None = None
    """Issue #36: where ``--prepare`` writes its pre-render report, and where
    the read-only monitor looks for one.

    Resolved by :func:`load_config` exactly the way ``run_state_file`` is
    (defaulting to ``chunks_dir/prepare_report.json``), and for the same
    reason: the writer and the reader are different processes, invoked at
    different times, and a path either of them *derived* would be a second
    rule to keep in step with the first. ``None`` only on a hand-constructed
    :class:`RunConfig`.

    Derived data, overwritten on every ``--prepare`` -- see
    :mod:`music_video_maker.prepare_report`."""

    shot_plan: Path | None = None
    """Optional authored per-chunk narrative direction (see
    :mod:`music_video_maker.shot_plan`).

    Without it every chunk is prompted with the same ``narrative_concept``,
    which gives a video with no progression. The plan is authored once and
    committed as data -- the render loop never calls an LLM."""

    vocal_stem: Path | None = None
    """Issue #25: optional isolated vocal stem used as H3's *conditioning*
    audio instead of the full mix.

    Conditioning only: Stage 5 still muxes the pristine master, and the stem
    is cut at exactly the spans Stage 2a computed from the master (see
    :mod:`music_video_maker.stems`). The file is produced by the operator off
    the render path (e.g. ``python -m demucs --two-stems=vocals``) and
    inspected before use -- never an inference call inside the pipeline.
    ``None`` means today's behaviour: condition on the mix."""

    transcript_file: Path | None = None
    """Issue #105 part 2: a transcript of this song's vocal stem, as
    ``python -m music_video_maker.draft_lyrics`` writes it (``*.words.json``),
    used as a second witness against forced alignment.

    Read, never produced, by a run: it adds ``transcript_*`` WARNING findings
    to the alignment quality report (a line placed far from where it was
    heard; singing no lyric line covers; lyric lines nothing sang) and moves
    no timestamp. Applies to the song's timeline only, like
    ``alignment_overrides``. Refused at load if missing or unreadable.
    ``None`` means no second witness, which is today's behaviour."""

    diarize: bool = False
    """Issue #101: detect which cast member is singing from the vocal stem.

    Off by default, and a run that leaves it off is byte-identical to one from
    before this field existed -- nothing is imported, no environment variable is
    read, and the manual ``[Name: Role]`` tags remain the whole mechanism.

    With it on, :mod:`music_video_maker.diarization` reads :attr:`vocal_stem`
    (required, and refused at load if absent -- diarizing a full mix is what
    made this not worth attempting) and writes
    ``AlignedSegment.characters`` on the segments **no tag covers**. An
    authored tag always wins; a disagreement with one is reported and never
    resolved. See that module's docstring and
    ``docs/vocalist-diarization.md``."""

    diarization_speakers: Mapping[str, str] | None = None
    """Issue #101: which cast member each detected speaker cluster is.

    Authored data, like the shot plan and ``[[alignment_override]]``: diarization
    produces clusters (``"SPEAKER_00"``), never names, so this mapping is the
    only thing that can turn one into a face -- and it is a human's statement
    after one listen, not an inference.

    ``None`` or empty with ``diarize = true`` is a legitimate **first run**:
    nothing is assigned and the run logs the cluster table (duration, turn
    count, first onset, an example lyric) to write this mapping from. Values
    are validated against ``cast`` at load, because a typo here attributes a
    whole verse to nobody.

    A value may name several cast members (issue #127) -- ``"A & B"``, the
    lyrics format's level-2 spelling, or a TOML list -- for a cluster that is
    the duet texture rather than one voice; it is stored as ``"A & B"``."""

    text_encoder: str | None = None
    """Issue #39: the ``CLIPLoader.clip_name`` every chunk of this run is
    encoded with -- e.g. ``"qwen3vl_32b_minimax_h3_int8_convrot.safetensors"``.

    A *server-side* name, resolved by ComfyUI inside its own
    ``models/text_encoders/`` on doris; never a path on the machine running
    this pipeline, and so never resolved against the config file's directory
    the way every real path field is.

    ``None`` (the default) leaves whatever the authored templates name, which
    is what every run to date has done. Naming one makes the encoder a
    run-level choice instead of a template constant -- the precision A/B this
    issue exists for swaps 4-bit AWQ for INT8 with the span, prompt, seed and
    conditioning stem all held fixed, and hand-editing a committed template to
    do that leaves the run with no record of which encoder made the pixels.
    Applies to both templates: each carries its own ``CLIPLoader``, and a pin
    that reached only the base path would give a mixed-encoder video."""

    face_treatment: str = "flattering"
    """Issue #62: whether this video wants faces **flattered** or **real**.

    One switch, because it is one decision, and it is a decision per *song*
    rather than per project. Derek, settling it after the v10 A/B: "for this
    song I want flattery, because I know that's what Dianne will want. For
    Storms, where the lead character is me, I want realistic."

    ``"flattering"`` (the default) is every render to date, including
    ``final_v10``, the current keeper: no adapter, and whatever
    :attr:`global_appearance` and ``CastMember.appearance`` ask for.

    ``"realistic"`` selects the realism adapter, its measured strength and
    its trigger word -- :data:`REALISM_LORA` and friends -- so the flag is
    genuinely one line rather than a label beside three others. Every one of
    those is still overridable explicitly: the preset is a default, never a
    lock, so a future adapter needs no code change to try.

    It deliberately does **not** silently strip the appearance fields when
    set to ``"realistic"``. Discarding config a human wrote is worse than the
    conflict it would avoid, and the fields are not always flattering --
    "weathered, unslept" is appearance direction that a realism adapter
    agrees with. What it does instead is *warn*, once, where the decision is
    made. See :func:`_warn_on_face_treatment_conflict`."""

    lora: str | None = None
    """Issue #62: a ``LoraLoaderModelOnly.lora_name`` spliced into both
    templates -- e.g. ``"h3-realism-people-t2v-i2v-r2v.safetensors"``.

    A *server-side* name resolved by ComfyUI inside its own ``models/loras/``
    on doris, exactly like :attr:`text_encoder` and for the same reason;
    never a path on the machine running this pipeline.

    ``None`` (the default) inserts no node at all, so the graph POSTed is
    byte-identical to every run before this field existed."""

    lora_strength: float = 1.0
    """Issue #62: ``strength_model`` on that node. The fal adapter documents
    1.0 as intended and 0.6-0.8 as "a lighter touch"; the lighter end is
    worth trying first here because a *realism* adapter is a plausible fight
    with a ``global_style`` that asks for a gently comic tone.

    Ignored when :attr:`lora` is ``None``, and recorded in the fingerprint
    either way -- strength decides the pixels as surely as the filename
    does."""

    lora_trigger: str | None = None
    """Issue #62: the adapter's trigger word (``"r34l1sm"`` for the fal
    realism LoRA), composed into every prompt as a leading style token.

    Its own field rather than something to bury in ``global_style``, so it
    cannot be set without a LoRA to trigger or left behind when one is
    removed -- the same "a property that must hold needs its own field" rule
    the setting and appearance fields exist under. Composed at the *front*,
    in the style position, deliberately: a trigger word is a tag, and giving
    it a sentence of its own would put it in the grammatical subject slot
    that ``docs/shot-writing-guide.md`` reserves for what the shot is about."""

    noise_seed: int = 0
    """Issue #38: the run-wide base seed each chunk of this run derives its
    own ``RandomNoise.noise_seed`` from -- see
    :func:`music_video_maker.workflow_graph.resolve_chunk_seed`, which adds
    the chunk id (and, for ``cli.py``'s ``--reseed``, a generation offset) so
    chunks differ deterministically instead of all rendering under this one
    value. The *derived* per-chunk value, not this field verbatim, is what
    reaches ``RandomNoise`` and what each chunk's fingerprint records.

    0 is what both committed templates have always incidentally carried, so
    chunk 0 of the default run renders byte-for-byte what this project has
    always rendered -- but the value now comes from the run and is written
    down, instead of being whatever the template file happened to hold.
    Bounded to ComfyUI's ``0 .. 2**64-1`` at load: an out-of-range value
    would be clamped server-side and the recorded seed would be a lie.

    A seed does not transport a composition across a change in precision,
    GPU, attention kernel, or resolution -- diffusion sampling is chaotic
    with respect to all four, so the same derived number on different
    numerics is a different video, not a higher-fidelity version of one."""

    alignment_overrides: tuple[AlignmentOverride, ...] = ()
    """Issue #42: authored corrections pinning specific aligned segments'
    spans, written as ``[[alignment_override]]`` tables with a mandatory
    ``reason``. The escape hatch for a model that provably mis-places a
    phrase when no single model is right everywhere -- adjudicated by the
    operator against stem energy, other models, and ears, then committed as
    run data. See :class:`~music_video_maker.contracts.AlignmentOverride`."""

    instrumental_shot_seconds: float | None = None
    instrumental_audio_gain_db: float | None = None
    """Attenuate the conditioning stem on *instrumental* chunks by this many
    dB. ``None`` (the default) leaves every stem at the master's own level,
    which is what every run before F26 did.

    H3 is an audio-driven lip-sync model and the chunk's stem is its
    conditioning signal, so an instrumental chunk handed full-level music
    gets a mouth animated to the music. Measured on "Deathless" v8: chunk
    30, which a viewer reported mouthing words with no audio, sat at
    -15.2 dB mean against -16.8 dB for a *sung* chunk. Rewording the
    prompt's instrumental clause (#73) reduced the effect and could not
    remove it, because the prompt is arguing with the conditioning signal
    and the conditioning signal wins.

    Attenuation only -- a positive value amplifies the very thing the
    defect is made of, and is refused at load. A voiced stem is never
    touched: it is the lip-sync ground truth.

    Safe on audio fidelity by construction: Stage 5 discards all generated
    audio and muxes the pristine master, so what H3 hears on an
    instrumental chunk affects pixels only. **Unverified against a
    render** -- the audio may drive more than the mouth, so a silenced
    chunk could come out static. Prove it on a ``--only-chunks`` slice
    before trusting it on a full run."""
    """Issue #27: the longest an *instrumental filler* chunk may run.

    ``None`` means the same ceiling sung chunks get (``max_chunk_seconds``)
    -- today's behaviour. Given its own value it becomes the editorial
    lever: sung shots want to stay short and break near lyric boundaries,
    while a 30s solo becomes four scene changes when it should be one
    continuous take. Slicing clamps it into H3's trained range with a
    warning; above 141 frames is unmeasured territory on this card and is
    warned about, not gated."""

    render_width: int | None = None
    render_height: int | None = None
    """Override the H3 node's ``width``/``height`` for this run.

    Resolution is a run-level choice, not a template constant: the same
    authored graph is rendered small to preview a shot plan cheaply and large
    for the finished video. It is also the single biggest lever on run time,
    because cost scales with the latent volume -- 1344x768 measured at
    ~9.25 min/chunk on the 4090 against ~3 min at 864x480, a 3.1x difference
    that tracks the 2.8x pixel-volume ratio almost exactly.

    ``None`` (both) leaves whatever the template was authored with. Both must
    be set together -- see :func:`_render_dimensions`. Values must land on
    H3's declared 32-pixel grid (``docs/h3-node-schema.md``: min 32, max
    16384, step 32)."""

    setting: str | None = None
    """Issue #32: where and when the whole video takes place, e.g.
    ``"London, UK -- contemporary, overcast winter"``.

    Composed into *every* prompt, so geography cannot drift between shots. It
    lives alongside ``global_style`` rather than inside it for the same reason
    appearance does not live in ``role``: it is a distinct kind of statement
    and deserves to be set and validated on its own.

    ``None`` is legal but warned about at load. The first full render walked
    out of a British front door into an American park -- terraced street and
    wheelie bins in one shot, Central Park and US emergency vehicles in the
    next -- because nothing named a place and H3 picked per shot from whatever
    each description implied. Silence is what produced the drift.

    Keep this to what is genuinely invariant for the *whole* video --
    era, geography, palette. Do not write anything into it that changes over
    the song's own arc (an army present, a detonation, a world before it is
    emptied): this string is composed unchanged into all 80-odd chunks, and a
    "Deathless" render put a still-standing world's own nouns ("medieval
    hosts, industrial armies, and nuclear glow all visible") into its 17
    post-detonation shots this way, because there was nowhere per-chunk for
    the change to live. Anything that changes over the song belongs in
    ``ShotPlanEntry.location`` (issue #78) instead, which now composes in
    place of this field for any chunk that sets it -- see
    ``prompting._setting_clause`` -- or in the `shot` line itself."""

    global_appearance: str | None = None
    """Issue #31: presentation direction applying to the whole cast, e.g.
    ``"everyone slim, trim and healthy looking"``.

    The per-member equivalent is :attr:`contracts.CastMember.appearance`. Both
    are separate from ``global_style`` (which is about the film, not the
    people) and from ``role`` (which is about who a character is)."""

    global_demeanour: str | None = None
    """Issue #74: expression/mood direction applying to the whole cast, e.g.
    ``"nobody smiles; this is a war"``.

    Follows the ``global_appearance``/``CastMember.appearance`` precedent
    (#31) exactly, one field over: two of the three cast-facing fields
    (``appearance``, ``global_appearance``) push toward a pleasant, relaxed
    face and none of them says anything about mood, so on a real render
    ("Deathless") the reference photo's own smile silently carried across
    eight and a half minutes of a video about massacre. This is the fix --
    composed into every prompt exactly where ``global_appearance`` is (see
    ``prompting.py``'s ``_single_character_clause``/``_multi_character_clause``).

    The per-member equivalent is
    :attr:`~music_video_maker.contracts.CastMember.demeanour`, matching
    :attr:`~music_video_maker.contracts.CastMember.appearance`'s own shape
    (#31's precedent, followed exactly).

    **State an endpoint, never a prohibition or a displacement.** Two
    findings drive this, both hard-won on this project:

    - *Prohibition does not hold.* #73 measured this directly: the corrected
      role ``"...never holding anything"`` rendered a bass guitar anyway,
      twice, because the tokens a diffusion prompt actually sees are
      "holding" and "anything" -- the negation itself carries no weight.
      ``"never amused"`` is the same shape and is expected to fail the same
      way. Say what IS true instead: ``"grave and unsmiling"``, not
      ``"never amused"``.
    - *Displacement compounds on the chained path* (#46). ``"looking a few
      years younger"`` reapplies to a frame that is already its own output,
      once per chained chunk, and drifts further each time. ``"increasingly
      grim"`` is the same shape. ``"grave, unsmiling"`` is a fixed point:
      restating it against a frame that already looks that way changes
      nothing, which is what makes it safe to restate every chunk.

    :func:`load_config` warns (never refuses -- a false positive here costs
    nothing but a log line) when a demeanour value matches either an
    unenforceable-prohibition pattern or a compounding-displacement pattern.

    Unlike ``appearance``, demeanour is **not** stripped from the chained I2V
    prompt variant (issue #46's ``include_appearance=False``): appearance
    describes how to read a *photo*, which the chained path has none of, but
    demeanour is behavioural direction the same shape as ``role`` -- it says
    what the character is like, not how to interpret a reference image -- so
    it stays composed on both paths, restated every chunk exactly like
    ``role`` always has been. ``None`` means no direction, never a
    fabricated default: the reference photo's own expression decides, as it
    always has."""

    avoid: tuple[str, ...] = ()
    """Issue #73: things this video must never depict. **Read by the
    authoring layer, never composed into a render prompt.**

    It was composed into every render prompt for exactly one full render of
    "Deathless", and it manufactured what it forbids. Measured as a
    single-variable A/B at an identical seed, one clause different:

    * chunk 72, whose shot has no climbing in it and whose character's
      ``role`` has no climbing in it -- WITH ``avoid = [..., "modern climbing
      equipment, ropes, harnesses or safety gear"]`` H3 rendered a full
      climbing harness, carabiners and a trailing rope on him. WITHOUT it,
      plain trousers, with the framing, background and both characters
      otherwise unchanged.
    * chunk 53, where the shot already has her climbing on a rope, was
      unaffected by the same clause.

    ``MiniMaxH3ReferenceToVideo`` exposes one ``prompt`` input into a single
    ``BasicGuider``. There is no negative-conditioning channel, so a
    prohibition cannot subtract; it can only add its own nouns to the only
    channel there is. Where the scene supplies no other source for those
    nouns, the prohibition becomes the source -- which is why it does damage
    precisely where it has nothing to suppress, and why one chunk alone reads
    as "inert".

    The authoring-side ``avoid`` (concept -> beats/prose) is untouched and
    still worth setting: a model reading English does treat it as an
    instruction. This field stays so a run can carry that intent to the
    authoring layer -- but nothing downstream of Stage 2b may compose it.
    """

    song_facts: tuple[str, ...] = ()
    """Issue #86: facts about *this song* the operator has established, which
    every authoring stage must see. **Read by the authoring layer, never
    composed into a render prompt** -- the same posture ``avoid`` above ends
    up in, for the same #73 reason.

    The gap this fills is the project's own recurring one, one level out: a
    property that must hold across the whole video needs its own field, and
    an operator's answer to "what is true about this song" had no field at
    all. The only way to state one was ``mvm-author <stage> --notes "..."``,
    which is interpolated into exactly one prompt and then gone -- not
    recorded in ``.authoring/``, not carried to the next stage, not in any
    input hash, so two concepts generated from identical inputs and different
    instructions were indistinguishable afterwards. Reviewing "Deathless"
    ``shot_plan_v6.toml`` the operator wanted two facts fixed -- that
    "mushroom" turns from literal fungi into a mushroom cloud, and that the
    island is *vaporised* rather than eroded -- and both happened to be
    honoured already because #69's ``reading`` had independently spotted the
    pun. That is luck, and it is the point.

    Short declarative statements, in the config so they are committed and
    diffable: ``["the narrator is unreliable", "the second character is a
    memory, never physically present", "the factory closed years ago"]``.
    Composed into every authoring stage's prompt the way ``global_style`` is,
    and hashed into every stage's inputs, so editing one reports its
    descendants stale by the comparison that already catches an edited lyrics
    file.

    ``--notes`` is unchanged and still the right tool for a one-off objection
    ("less handheld, hold the wides"). This is for the facts that must not
    have to be retyped.

    Deliberately **not** accompanied by a check that the plan "honours" a
    fact: that is not mechanically decidable, and pretending otherwise is the
    kind of lint this project has already had to retire twice (#60, #76). The
    value here is durability and visibility, not enforcement.

    Named ``song_facts`` rather than ``facts`` because this is a flat
    namespace shared with render settings and "facts" alone says nothing
    about what they are facts *about*; and rather than ``notes`` because
    ``--notes`` is deliberately the transient one and reusing the word would
    blur the exact distinction this field draws."""

    lyric_literalness: str = DEFAULT_LYRIC_LITERALNESS
    """Issue #67: how literally this video reads its lyrics -- one of
    :data:`LYRIC_LITERALNESS_BANDS`. **A directorial choice, and until this
    field existed it was one fixed opinion distributed across four preambles
    and two lints with no way to say "not this time".**

    * ``"free"`` -- the song supplies mood, tempo and title. The video is its
      own idea and may share nothing else with the words. The shot-vs-lyric
      lint (#37) is silenced outright, because at this end of the range a
      lyric naming an object the plan stages elsewhere is the brief, not a
      defect.
    * ``"thematic"`` -- the default, and today's behaviour: the video tells a
      story the song is about, and specific images surface where they land
      well. Lints exactly as they were.
    * ``"literal"`` -- every nameable object and action in a line is on
      screen in the chunk that sings it. The shot-vs-lyric lint is promoted
      to the error tier *in the authoring layer*, so a generated plan that
      leaves one unstaged is revised rather than merely annotated.

    **The render path never reads this.** It is tempting to treat
    ``prompting._lyric_clause`` -- the literal lyric text composed into every
    prompt -- as the knob and turn it down at ``free``. It is not a
    literalness knob, it is the lip-sync conditioning: those words are what
    H3 mouths, and softening them would break sync on every voiced chunk,
    which is the one thing this project exists for. The dial lives entirely
    in the authoring layer and in the lints, and this is written down here
    rather than discovered in a render because the wrong place to put it is
    the obvious one.

    It reaches a composed prompt only through the ``shot`` text an authored
    plan carries, so ``ChunkFingerprint.prompt_hash`` already covers its
    effect and ``--resume`` needs no new fingerprint field."""

    prompt_format: str = DEFAULT_PROMPT_FORMAT
    """Issue #99: one of :data:`PROMPT_FORMATS`. **Opt-in, and unmeasured on
    pixels when it shipped.**

    H3's model repo publishes a prompt grammar for its reference-conditioned
    mode (``docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md``) whose
    ``retention_analysis`` section states, per input, what that input is for
    -- ``<Audio 1>: fully_copy`` and so on -- and whose ``<d>``/``</d>`` are
    special tokens in the H3 text encoder (ids 151669/151670, verified in
    doris's ComfyUI). A free-form prompt states none of that, so the model
    falls back on each input's default role. ``"structured"`` composes the
    *same sentences* the prose path does, re-housed in that grammar plus the
    routing declarations, so an A/B between the two varies format and not
    content -- see ``prompting._compose_structured_prompt``.

    Refused alongside ``i2v_continuity``: the grammar binds each
    ``<Picture k>`` to a staged reference photo and the chained graph has
    none. ``ChunkFingerprint.prompt_hash`` already covers the change, so
    ``--resume`` cannot mix formats inside one video and no new fingerprint
    field is needed."""

    lyric_language: str = DEFAULT_LYRIC_LANGUAGE
    """Issue #99: the language tag composed inside ``<d>[...]`` when
    ``prompt_format = "structured"``; the guide preserves the original
    language of lyrics and tags it. Never read by the prose path."""

    cinematography: str | None = None
    """Issue #53: the whole-video film-direction language -- stock, lens,
    depth of field, lighting philosophy, grade -- e.g. ``"35mm film, shallow
    depth of field, warm natural light"``.

    Before this field existed, that language had nowhere to live except
    ``global_style``, which quietly became a junk drawer for six different
    kinds of statement (band/genre, film stock, lighting, lens, tone, and
    editing continuity, all in one string). ``global_style`` is meant to
    narrow back to genre and tone; this is the film's *look*.

    Composed into every prompt at a fixed position, right after
    ``global_style`` -- see ``prompting.py``'s ``_compose_prompt``. Both
    fields are optional and independent, so a config written before this
    field existed keeps loading and rendering unchanged; ``None`` composes
    nothing. Camera *movement and framing* is a different, per-shot kind of
    statement and belongs in :attr:`music_video_maker.shot_plan.ShotPlanEntry.camera`
    instead -- see that field's docstring for why sentence position matters
    there in a way it does not here."""

    cinematography_profile: Profile | None = None
    """Issue #55: a locked "house style" this run inherits look fields from --
    :data:`music_video_maker.profiles.LOOK_FIELDS`, currently
    ``cinematography``, ``face_treatment``, ``lora``, ``lora_strength`` and
    ``lora_trigger``.

    Without a lock, every video re-rolls the look from scratch and a
    catalogue of videos has no through-line -- the way an A24 film is
    identifiable before the title card, a body of work under one profile
    should be too. This holds the *loaded* :class:`~music_video_maker.profiles.Profile`,
    not the path a config named -- the path is on ``Profile.path`` if
    needed.

    The run config always wins on a field it sets itself (see
    :func:`~music_video_maker.profiles.resolve_look`): a profile fills in
    only the look fields this config left unset, never overrides one it
    did set. The alternative -- profile beats run config -- would mean a
    single video could never deviate from a house style without editing the
    file every other video in the catalogue shares, which is exactly the
    coupling that makes locking a look dangerous in the first place.

    ``None`` (the default) means no profile: every config written before
    this field existed keeps loading and rendering exactly as it always
    has, since nothing here changes a value that config already sets."""

    cinematography_profile_overrides: tuple[str, ...] = ()
    """Which of :data:`~music_video_maker.profiles.LOOK_FIELDS` the run config
    set for itself, beating a profile that also set them.

    Its own field because **it cannot be recomputed after the fact.** A
    resolved :class:`RunConfig` cannot tell "the run config set this" from
    "the dataclass defaulted it": ``lora_strength`` defaults to ``1.0``, not
    ``None``, so a reconstruction from the finished object reports it
    overridden on every run that names a profile at all -- which is how this
    was found. The distinction only exists while the raw TOML is still
    visible, i.e. inside :func:`load_config`, so that is where it is written
    down.

    Empty when there is no profile, and empty when a profile's every field
    was inherited untouched."""

    between_chunk_min_free_vram_gb: float | None = None
    """Issue #23: optional free-VRAM floor re-checked *between* chunks.

    ``None`` (the default) means the between-chunk reading is logged and never
    gates the run. This is deliberately NOT ``min_free_vram_gb``: that floor
    describes a cold card before anything is loaded, while mid-render ComfyUI
    holds H3's 19995 MB staged and does not unload between prompts, so a
    healthy reading on the 4090 is 1.5-5 GB. Measured on doris 2026-08-08:
    20.72 GB free before chunk 0, 1.54 GB before chunk 1 of the same run.
    Equating the two aborted the run after its first chunk.

    Set it only to a figure you have watched your own card hold steadily
    mid-render. Even then it is a blunt instrument: our own workload swings
    several GB between sampling and VAE decode, so a threshold tight enough to
    catch a 2 GB intruder will fire on us instead."""

    release_vram_between_chunks: bool = True
    """Release ComfyUI's models (``POST /free``) before every chunk after one
    that rendered, and wait for the card to read back ``min_free_vram_gb``
    before submitting the next (2026-09-21).

    On ComfyUI 0.35.1 / torch 2.14, H3 resident between chunks leaves under
    1 GB free with no other tenant on the card (0.82 GB measured 2026-09-20),
    so ``between_chunk_min_free_vram_gb`` could not tell this run's own weights
    from an intruder and no multi-chunk run could pass it. After a release the
    card should read cold, so the cold floor is a real test again, and a
    failure to come back genuinely means something else holds the memory.
    Costs one re-stage of H3 per chunk. Turn it off only on a stack where you
    have watched the resident figure clear your between-chunk floor."""

    acknowledge_unproven_envelope: bool = False
    """Allow this run to submit chunks larger than anything proven on this card
    (issues #24, #98).

    Off by default, and off is a **refusal**, not a warning:
    ``envelope.check_render_envelope`` raises before any GPU time when a chunk's
    frame count or resolution exceeds every point in
    ``envelope.PROVEN_ENVELOPES`` for this run's hardware profile name. The
    existing VRAM defences ask what *else* is on the card; this one asks how big
    the thing being submitted is, which is the axis nothing checked -- and on
    this host an over-committed card does not raise CUDA OOM, it goes silent and
    needs a power cycle (issue #24).

    Setting it true is a statement that a human is at the keyboard for this run.
    It is what ``docs/runbook-288-frame-proof.md`` has you set for the attended
    one-chunk proof, and the proof's *result* is then recorded as an
    ``EnvelopePoint`` so the next run passes on evidence instead of on an
    acknowledgement. Leaving it true afterwards is the same mistake as leaving
    an assertion disabled.

    Deliberately **not** in ``ChunkFingerprint``: it changes no pixel and gates
    no output, so a resume must not re-render on account of it. Every
    pre-existing config means false, which is the behaviour every pre-existing
    config already had on any run whose chunks are inside the envelope --
    "Deathless" v13's 192 frames at 864x480 among them."""

    counterpoint_placement: str = "proportional"
    """Issue #129, opt-in: how a ``[simultaneously]`` counterpoint stream with no
    ``@on`` anchors is placed. ``"proportional"`` (default, the #33 rule) or
    ``"call-and-response"``: the second voice answers in the gaps of the spine,
    each line starting on the held last word of a spine line and ending just past
    the next spine phrase's start. Explicit anchors always win. See
    ``docs/lyrics-format.md``."""

    refine_spine_onsets: bool = False
    """Issue #129, opt-in: move each ``[simultaneously]`` spine line's first word
    to the loudness onset inside its aligned span. Forced alignment glues a line's
    first word to the previous word's end, so across a held note or a sung-through
    breath it starts early: on one real duet, 1.29 s mean error over 8 phrase
    starts, 0.04 s with this on (``small``; 0.43 with ``base``). Only spine first
    words move; overrides still win. See docs/lyrics-format.md."""

    alignment_model_size: str = DEFAULT_ALIGNMENT_MODEL_SIZE
    """Which whisper model Stage 1's forced alignment loads.

    ``align()`` always took a ``model_size``, but nothing ever passed it, so
    every run was pinned to ``"base"`` and the only remedy for a bad alignment
    was hand-authored ``[[alignment_override]]`` tables (issue #42) -- one per
    segment, which stops scaling the moment more than a handful are wrong.

    Measured on "Deathless" (8:32, heavily instrumented), same audio and
    lyrics, only this value differing:

    ==========  ========  ==============  =================
    model       segments  voiced total    last vocal placed
    ==========  ========  ==============  =================
    ``base``    49        77.2s (15.1%)   3:11
    ``small``   57        187.2s (36.6%)  8:21
    ``medium``  --        see below       --
    ==========  ========  ==============  =================

    ``base`` believed the singing stopped at 3:11 of an 8:32 track, which would
    have rendered 56 of 71 chunks as "performs silently, no lyric to sing"
    against a master that has her audibly singing -- a video-destroying result
    that raises no error and is only visible after hours of GPU time.

    Bigger is **not** automatically better, which is why this is a per-run
    value and not a new default. On "The Lucky Ones" both ``small`` and
    ``medium`` hallucinated the vocoded tail lines into the dead outro where
    ``base`` was correct (issue #42); on "Deathless" ``medium`` placed a lyric
    17s before any vocal energy exists and dumped two closing-refrain segments
    into the trailing silence. Measure per song; the alignment quality report
    (issue #35) is what to measure with.

    Defaults to ``"base"`` so every config written before this key existed
    aligns exactly as it always did."""

    timing_unverified_share: float = TIMING_UNVERIFIED_SHARE
    """Issue #104 (a): a sung chunk is recorded as *timing unverified* (in
    ``run_state.json``, the log and the review page) when at least this share of
    its words score under the alignment-confidence floor (0.35). In ``(0, 1]``;
    lower flags more chunks. Record-only: it never changes what renders -- see
    ``alignment_quality.TIMING_UNVERIFIED_SHARE`` for how the default was chosen."""

    strict_alignment: bool = False
    """Issue #35: fail the run when the alignment-quality check finds problems
    above its thresholds, instead of only reporting them.

    Off by default, deliberately: a real song always has some odd segments, so
    refusing by default would be wrong. Turn it on for an unattended long run,
    where the alternative is spending ~2.9 h of GPU time on a timeline that
    was already known to be broken in the ~6 s alignment takes."""

    resume_ignore_prompt_changes: bool = False
    """Issue #34: on ``--resume``, reuse a cached chunk whose span is unchanged
    but whose *prompt* is not -- an edited shot plan, cast role, or global
    style.

    Off by default, so a resumed run reflects the config it was given. Turn it
    on when the change is cosmetic and a full re-render is not worth the GPU
    hours: at ~3.7 min/chunk, picking up a typo fix in one shot line costs
    ~2.4 h across a 39-chunk song.

    It covers the *content* tier only. A chunk whose span, frame count or
    render resolution moved is re-rendered regardless -- that is a desync (or,
    for resolution, a concat that Stage 5 cannot copy), not a cosmetic
    difference, and no flag makes it reusable."""

    resume_require_same_stack: bool = False
    """Issue #95: on ``--resume``, re-render a cached chunk that a *different*
    ComfyUI/torch build produced.

    Off by default, and that default is the finding rather than a convenience.
    Measured 2026-09-20: three "Deathless" chunks re-rendered after the
    0.30.2/2.13.0 -> 0.35.1/2.14.0 upgrade, same config and same seeds,
    matched on every fingerprint field and on zero decoded frames (mean
    absolute pixel difference 3.99 / 5.43 / 22.27 of 255). So the mixing is
    real -- but the only way to un-mix it is to re-render the whole video,
    because the old ComfyUI is gone, and at ~3.7 min/chunk that is five hours
    across an 80-chunk song to remove a difference nobody may be able to see.
    A run does not get to spend that on the operator's behalf, so by default
    the run *reports* the split (``ResilientRunner`` names each stack and its
    chunk count when the run ends) and reuses the chunks.

    Turn it on for a keeper render where the video must come from one build
    throughout. A chunk whose stack was never recorded -- every chunk in a
    pre-#95 state file -- is *unknown*, not different, and this flag never
    re-renders it: refusing a chunk for a stack nobody wrote down would
    re-render whole songs over no evidence at all."""
    segments: tuple[Segment, ...] = ()
    """Issue #66: second timelines rendered around the song -- a spoken
    prologue, an epilogue, or both.

    Each ``[[segment]]`` table names its own recording (``audio``), its own
    text (``script``, in lyrics format), an optional ``shot_plan`` authored
    against *that* timeline's chunk ids, and ``position`` (``"before"`` --
    the default -- or ``"after"``). Empty, which is every config written
    before this existed, means one timeline and a pipeline that behaves
    exactly as it always did: no second alignment, no second chunks
    directory, no change to the concat.

    A sequence rather than a ``prologue`` field, deliberately. An epilogue is
    the same machinery (Thriller opens with four minutes of film and closes
    with a laugh), and a bespoke ``prologue`` key guarantees a second
    implementation for the laugh at the end.

    Parsed and validated by :mod:`music_video_maker.timelines`, including the
    closed key set -- TOML binds a bare key to whichever table precedes it,
    and a ``[[segment]]`` table is the last thing anybody adds to a config,
    so a top-level setting written below one would silently become a segment
    key (see :data:`~music_video_maker.timelines.SEGMENT_KEYS` for the two
    times this repo has already paid for that)."""

    silent_output: bool = False
    """Issue #22: assemble a final video with **no audio stream at all**.

    This suspends one of the project's non-negotiable invariants ("the master
    audio track is the only audio in the final video"), which is why it is a
    named field with a loud warning rather than a quiet default. It does not
    touch the other one: the concat pass still passes ``-an``, so H3's own
    generated audio is discarded exactly as before.

    The case it exists for is a rear-projection backdrop for a live band: the
    band *is* the audio, and shipping a file with an audio track risks
    double-audio if someone's playback rig un-mutes it.

    A silent run loses the accidental safety net a muxed run has. Measured on
    the finished "Deathless" render: the chunk timeline ends at 513.917s
    against a 512.080s master, because the last tile is padded up to H3's
    124-frame floor -- and the mux's ``-shortest`` silently trimmed 47
    rendered frames to hide it. With no audio there is nothing to trim
    against, so the same pipeline emits a file 1.84s longer than the track it
    was cut to. Pass ``expected_duration`` to
    :func:`~music_video_maker.assembly.assemble_final_video` when that
    difference matters, i.e. whenever something else is playing to the same
    clock."""

    subtitles: bool = False
    """Issue #131: write lyric subtitles for the finished video. ``final_video.srt`` /
    ``.vtt`` (plus one pair per strand and a per-word pair) land beside it, built from the
    run's own alignment with ``[[alignment_override]]`` applied, and -- when the video has
    audio -- the same text is muxed in as soft ``mov_text`` streams (one per strand, one for
    words). Off by default: with it off, assembly is exactly what it always was. Single
    timeline only (a prologue/epilogue shifts every cue; logged and skipped), and a silent
    (``silent_output``) run gets the sidecars alone."""

    duration_tolerance_seconds: float = DEFAULT_DURATION_TOLERANCE_SECONDS
    """Issue #22: how far the finished file's measured duration may drift
    from the master track's own duration before
    :func:`~music_video_maker.assembly.assemble_final_video`'s
    ``expected_duration`` check raises. Only consulted when ``silent_output``
    is true -- the music-video path never probes duration at all. Defaults
    to one frame at 24 fps rounded up, which is a starting point, not a
    measured figure; a real playback rig's tolerance should come from the
    show's actual frame rate and sync requirements."""

    instrumental_coverage: bool = True
    """Render the unvoiced spans too -- intro, outro, and every instrumental
    break -- so the chunk timeline covers the whole track contiguously.

    On by default because the alternative is silently broken: Stage 5 concats
    chunks end to end, so any unrendered span is squeezed out of the video
    while the muxed master audio keeps it. A typical song is under half
    vocals, which means a short video whose every chunk after the first
    instrumental plays against the wrong moment of the song. Turn it off only
    to reproduce the old voiced-spans-only behaviour."""

    boundary_overrun: bool = False
    """Issue #100: choose each chunk boundary where the content wants it and
    render the next valid H3 length *past* it, discarding the overrun at
    assembly -- quantize the work, not the boundary.

    Off by default, and one of the flags that has to stay that way until
    something has rendered. It re-cuts every boundary in the song, which
    invalidates every mp4 already on disk and every chunk a ``--resume`` would
    otherwise reuse; it costs a few per cent of extra rendered frames; and it
    puts up to one grid step (0.708 s) of the *next* phrase into each chunk's
    own conditioning audio, which is an audio-driven lip-sync model being told
    about a line it is not showing. The argument for it is strong and the
    measurement on this project's own material does not exist: the pipeline
    that proposed it measured 3.7% extra frames on a 22-shot clip of theirs.

    Requires ``instrumental_coverage`` (ignored, loudly, without it), and is
    refused alongside ``i2v_continuity`` -- see :func:`load_config`."""

    check_join_words: bool = False
    """Before any spend, independently transcribe +-1.5 s of the vocal audio
    (``vocal_stem`` if set, else the master) around every chunk join and report
    each join that falls inside a sung word (``join_witness``). Needs the
    ``[align]`` extra; runs on CPU. ``strict_alignment`` turns a finding into a
    refusal. Reports only -- it never moves a join. Off by default."""

    join_check_model_size: str = "base"
    """Whisper size used by :attr:`check_join_words`."""

    join_check_language: str | None = "en"
    """Whisper language code for :attr:`check_join_words`; ``None`` auto-detects
    (unreliable on a 3 s clip of singing)."""

    phrase_aware_slicing: bool = False
    """Choose every chunk boundary at once so that no sung phrase is cut in
    two when the chunk window can hold it whole (see
    ``slicing._plan_phrase_boundaries``).

    The default tiling decides boundaries by grid arithmetic and lands 24 of
    "Deathless"'s 79 boundaries inside a phrase (#70); a viewer sees the
    singer restart mid-word across two independently rendered shots. This
    plans the whole timeline over every grid-valid tiling instead, so a move
    is paid for by slack anywhere in the passage, not only by the two chunks
    either side of the boundary -- which is the budget #70's local preference
    never had. A phrase longer than ``max_chunk_seconds`` is cut at an
    inter-word gap and logged.

    Off by default: it moves chunk starts across the song, so every existing
    shot plan's anchors drift and must be carried over with
    ``python -m music_video_maker.authoring.replan`` before a render. Requires
    ``instrumental_coverage`` (ignored, loudly, without it); refused alongside
    shot-plan ``length_seconds`` requests; composes with ``boundary_overrun``
    (which then only has the cuts this could not avoid left to move) and with
    issue #79's always-on onset preference (which can never re-introduce a
    cut)."""

    i2v_continuity: bool = False
    """Issue #12: enable seed-and-feed I2V bridging between chunks."""

    lipsync_backend: str = "minimax_api"
    """Which backend makes the lip-synced shots -- see ``lipsync.py``.
    ``minimax_api`` (the hosted API; default, and the only backend a final
    render may ship), ``local_draft`` (a free local model for iteration, not
    yet integrated), or ``local_h3`` (the open weights through ComfyUI --
    locked unless :attr:`h3_authorization_file` names a file that exists).
    Validated at load, so a locked or unknown backend fails before any
    alignment or GPU time; ``i2v_continuity`` is refused on the hosted
    backend when the run starts, because its request shape is
    reference-to-video only."""

    quality_tier: str = "draft"
    """``draft`` (MiniMax-H3-Max at 480P, or a local draft model) or
    ``final`` (MiniMax-H3 at 2K, ``minimax_api`` only). Independent of the
    backend; recorded on every shot's provenance record, and a final-grade
    render, publish or package refuses draft-tier shots."""

    h3_authorization_file: Path | None = None
    """The written authorization MiniMax grants for running the H3 open
    weights inside an Excluded Territory (https://platform.minimax.io/h3-license).
    ``local_h3`` refuses to run unless this names a file that exists."""

    local_draft_model: str | None = None
    """Which local draft model ``local_draft`` drives. None are integrated
    yet (``lipsync.LOCAL_DRAFT_MODELS``), so the backend currently refuses."""

    i2v_workflow_template: Path | None = None
    """Issue #12: the separate I2V-path template used for every chunk after a
    successful predecessor. Required when ``i2v_continuity`` is set -- the I2V
    graph is a different node topology (``MiniMaxH3ImageToVideo``), not a
    tweak of the reference-to-video one, so it is a second authored template
    rather than a rewrite of the first."""

    i2v_reanchor_interval: int | None = None
    """Issue #28: break the chain every N chunks (``chunk_id %% N == 0``) so
    accumulated drift is re-anchored against the cast photo and the vocal
    stem. ``None`` never re-anchors deliberately; the chain still breaks
    wherever a chunk is ineligible or a predecessor degrades."""

    i2v_require_seed_face: bool = True
    """Issue #47: refuse to chain from a seed frame with no usable face in it.

    The chained node has no ``ref_images``, so the seed frame is the *entire*
    identity conditioning. When the previous shot ends on the back of the
    performer's head, the next shot has nothing to build a likeness from and
    invents one -- which is what made the lead visibly become a different
    person mid-video. Such a chunk falls back to the base reference path, where
    the cast photo is a real reference and the vocal stem is back.

    On by default: chaining from a faceless frame has no upside, and the cost
    of the check is one small local detection per boundary. Set ``false`` to
    restore the pre-#47 behaviour (or to run without OpenCV installed)."""

    i2v_min_seed_face_fraction: float = DEFAULT_MIN_FACE_FRACTION
    """Issue #47: minimum face area, as a fraction of the frame, for a seed
    frame to count as carrying identity. See
    :data:`music_video_maker.faces.DEFAULT_MIN_FACE_FRACTION` for how the
    default was calibrated against real seed frames."""

    i2v_min_seed_face_similarity: float | None = None
    """Issue #49: minimum SFace cosine similarity between a seed frame's
    largest face and the active cast member's reference photo, for that frame
    to be trusted as *her* face rather than merely *a* face -- a third floor
    on top of :attr:`i2v_min_seed_face_fraction`'s area check and
    :func:`music_video_maker.faces.detect_faces`'s own confidence floor.

    ``None`` (the default) means recognition is OFF: the gate behaves exactly
    as issue #47 shipped it, detection-only. This is deliberately **not**
    defaulted to the calibrated
    :data:`music_video_maker.faces.DEFAULT_MIN_FACE_SIMILARITY`, even though
    that value is ready to use: doing so would silently change the behaviour
    of every config written before this key existed. The SFace weights this
    check needs are 38.7 MB and deliberately not committed to this repository
    (issue #51, ``docs/seed-face-recognition.md``), so defaulting it on would
    make every pre-existing config with ``i2v_continuity`` enabled start
    refusing every chain boundary the next time it runs, until its operator
    fetches a model they never asked for. Same "a new knob leaves every
    pre-existing config byte-identical" rule :attr:`alignment_model_size`
    follows.

    An operator opts in explicitly by setting this to
    :data:`~music_video_maker.faces.DEFAULT_MIN_FACE_SIMILARITY` (0.34, the
    measured recommendation) or their own value -- see that constant's
    docstring and ``docs/seed-face-recognition.md`` for the calibration.
    Once set, :func:`load_config` refuses to start a run that cannot honour
    it: see the SFace pre-flight check inside :func:`_validate`. A checkout
    with no model on disk must fail loudly before any GPU time is spent, not
    hand the operator a silently weaker detection-only gate while reporting
    success -- the run-time per-frame failure path (`degrade, never raise`)
    is for *unpredictable* things like an unreadable frame or a reference
    photo with no detectable face, not for a model file the operator could
    have checked at load time."""

    i2v_chain_scope: str = "instrumental"
    """Issue #28: which chunks may take the chained (fl2va) path when
    ``i2v_continuity`` is on -- ``"instrumental"``, ``"all"`` or ``"none"``.

    The chained node has NO audio-conditioning input, so a chained chunk
    cannot lip-sync. ``"instrumental"`` (the default) chains exactly where
    that trade is free: seamless boundaries through solos and intros, every
    lyric line still on the audio-conditioned base path. ``"all"`` chains
    everything and warns about the consequence; ``"none"`` scopes chaining
    off entirely."""

    # -- Issue #19 GPU-custody seam. All optional with defaults. --- #

    min_free_vram_gb: float = 16.0
    """Issue #19 custody pre-flight: the absolute free-VRAM floor, in GB, a
    run must clear before rendering starts. An absolute number, deliberately
    mirroring ``min_free_disk_gb``.

    Set to **the lowest free-VRAM figure at which a render has ever
    demonstrably succeeded** -- ~16.4 GB, measured repeatedly on doris with
    the desktop session and other GPU services resident. Everything below that
    is untested; everything at or above it is proven. See
    ``custody.DEFAULT_MIN_FREE_VRAM_GB`` (the same 16.0) for the full
    reasoning.

    **H3's staging figures are not the floor.** ComfyUI's own load lines
    report ``MiniMaxH3`` 19995 MB for the diffusion model, plus a 14956 MB
    text encoder, a 4965 MB video VAE and a 576 MB audio VAE, loaded and
    offloaded around each other rather than co-resident -- which is why the
    blueprint's "~42.5 GB appetite" never materialized, and why renders
    succeed at 16.4 GB free. (This field was once declared twice in this
    class, and the second docstring called 19995 MB "a hard floor for any
    run" beside this same 16.0 default; the default and the measured
    successes both contradict that, so it was dropped when the duplicate
    was.)

    This number has been wrong in both directions. It began as a *fraction of
    the profile's nominal VRAM* (90% of 24 GB = 21.6 GB) -- an assumption, and
    too strict. It was then 12.0 until 2026-08-07 -- below anything ever
    demonstrated -- and it green-lit a run onto a contended card that then
    went silent rather than raising CUDA OOM, wedging the host.

    Note this is a *point-in-time* check. It cannot see another process
    claiming the card mid-run, which is exactly how that incident started:
    doris then shared one 4090 between four independent workloads. Confirm the
    card is genuinely clear before a long run; stopping the one tenant you know
    about is not the same as freeing the card. (``ResilientRunner`` now
    re-reads free VRAM between chunks as well; that is a second check, not a
    reason to skip this one.)"""

    def real_likenesses(self) -> tuple[str, ...]:
        """Cast members whose reference photo depicts a real, identifiable
        person (issue #56) -- so #51's likeness question ("whose consent does
        this run depend on?") is something a run can be *asked*, not
        something that has to be remembered.

        Every cast entry not marked :attr:`~contracts.CastMember.synthetic`.
        This needs no special case for a ``voiced_by`` entry with no image of
        its own: :func:`_resolve_cast_voicing` already inherited the
        performer's own ``synthetic``/``origin`` facts onto it, along with
        the performer's photo, at load time -- so ``member.synthetic`` is
        already the right answer for *this* entry's use of that photo.
        Sorted, for a stable, diffable result (``cli.main`` logs this at INFO
        for every run that has at least one)."""
        return tuple(sorted(name for name, member in self.cast.items() if not member.synthetic))


_ALLOWED_OVERRIDE_KEYS = {f.name for f in dc_fields(RunConfig)}


def _fail(field_name: str, message: str) -> NoReturn:
    """Log and raise a :class:`ConfigError` for a validation failure."""
    logger.error("config validation failed for field=%s: %s", field_name, message)
    raise ConfigError(f"{field_name}: {message}")


def _read_toml(path: Path) -> dict:
    try:
        with path.open("rb") as fh:
            return tomllib.load(fh)
    except FileNotFoundError as exc:
        logger.exception("Config file not found: %s", path)
        raise ConfigError(f"config file not found: {path}") from exc
    except OSError as exc:
        logger.exception("Failed to read config file: %s", path)
        raise ConfigError(f"config file unreadable: {path} ({exc})") from exc
    except tomllib.TOMLDecodeError as exc:
        logger.exception("Failed to parse TOML config file: %s", path)
        raise ConfigError(f"malformed TOML in config file {path}: {exc}") from exc


def _require(merged: dict, key: str) -> object:
    if key not in merged or merged[key] is None:
        _fail(key, "missing required field")
    return merged[key]


def _resolve_path(value: object, base_dir: Path) -> Path:
    candidate = value if isinstance(value, Path) else Path(str(value))
    return candidate if candidate.is_absolute() else base_dir / candidate


CAST_KEYS = frozenset(
    {"role", "image", "appearance", "demeanour", "voiced_by", "synthetic", "origin"}
)
"""Every key a ``[cast.<Name>]`` table may contain. Closed set, for the same
reason :data:`HARDWARE_KEYS` is: a misspelled ``appearence`` that is silently
ignored is config that reads as applied but never reaches a prompt."""

ORIGIN_REQUIRED_KEYS = frozenset({"model", "prompt", "seed", "created"})
"""Every ``[cast.<Name>.origin]`` key that is *required* (issue #56). Not a
closed set the way :data:`CAST_KEYS` is -- an origin table may carry extra
scalar keys (sampler settings, step count, a hosted API's job id; the design
doc names "sampler settings" as provenance worth keeping) -- so this only
names what :func:`_build_cast_origin` refuses to build without."""


def _parse_origin_created(name: str, value: object) -> str:
    """Normalize ``[cast.<name>.origin].created`` to an ISO-8601 string.

    Two spellings are accepted on purpose (issue #56 says "pick, document"):
    a bare TOML date (``created = 2026-08-23``, which ``tomllib`` parses as
    ``datetime.date``) or a quoted ISO string (``created = "2026-08-23"``).
    Both normalize to the same ``str`` here, so every downstream consumer of
    a loaded config -- logging, the consistency report, a future regenerate
    command -- sees one type regardless of which style the file used."""
    if isinstance(value, datetime.datetime):
        return value.date().isoformat()
    if isinstance(value, datetime.date):
        return value.isoformat()
    if isinstance(value, str):
        try:
            return datetime.date.fromisoformat(value).isoformat()
        except ValueError:
            pass
    _fail(
        f"cast.{name}.origin.created",
        f"must be a date (a bare TOML date, e.g. 2026-08-23, or a quoted ISO-8601 "
        f"string 'YYYY-MM-DD'), got {value!r}",
    )


def _build_cast_origin(name: str, raw_origin: object) -> CastOrigin:
    """Build and validate :class:`CastOrigin` from a ``[cast.<name>.origin]``
    table (issue #56). Required keys are checked for presence and type;
    everything else is carried through as :attr:`CastOrigin.extra`, scalars
    only -- see that field's docstring for why the table is free-form rather
    than a second closed vocabulary."""
    if not isinstance(raw_origin, dict):
        _fail(
            f"cast.{name}.origin",
            f"must be a table with {', '.join(sorted(ORIGIN_REQUIRED_KEYS))} keys, "
            f"got {raw_origin!r}",
        )
    missing = sorted(ORIGIN_REQUIRED_KEYS - set(raw_origin))
    if missing:
        _fail(
            f"cast.{name}.origin",
            f"missing required key(s): {', '.join(missing)} (issue #56 -- an invented "
            "character needs its provenance recorded to be regenerated or extended later)",
        )

    model = raw_origin["model"]
    if not isinstance(model, str) or not model.strip():
        _fail(f"cast.{name}.origin.model", f"must be a non-empty string, got {model!r}")

    prompt = raw_origin["prompt"]
    if not isinstance(prompt, str) or not prompt.strip():
        _fail(f"cast.{name}.origin.prompt", f"must be a non-empty string, got {prompt!r}")

    seed = raw_origin["seed"]
    if not isinstance(seed, int) or isinstance(seed, bool):
        _fail(f"cast.{name}.origin.seed", f"must be an integer, got {seed!r}")

    created = _parse_origin_created(name, raw_origin["created"])

    extra: list[tuple[str, object]] = []
    for key in sorted(set(raw_origin) - ORIGIN_REQUIRED_KEYS):
        value = raw_origin[key]
        if isinstance(value, (dict, list)):
            _fail(
                f"cast.{name}.origin.{key}",
                "must be a scalar value (string, integer, float or boolean) -- this is "
                "a provenance record, not a place for structured config",
            )
        extra.append((key, value))

    return CastOrigin(
        model=model.strip(), prompt=prompt.strip(), seed=seed, created=created, extra=tuple(extra)
    )

_PROHIBITION_PATTERN = re.compile(r"\b(never|without|no)\b", re.IGNORECASE)
"""Issue #73's own list of prohibition markers, applied to ``role`` and
``demeanour`` text. The corrected ``role`` that still rendered a bass guitar
read '...never holding anything' -- 'never'/'no'/'without' are the words a
human reaches for to write a prohibition, and none of them survive as tokens
a diffusion prompt actually conditions on."""

_VOCAL_EXCEPTION_PATTERN = re.compile(
    r"\b(sing|sings|singing|sung|vocal|vocalist)\b", re.IGNORECASE
)
"""Exempts the one prohibition pattern this project already relies on and
that already works for a completely different reason: 'never sings' /
'background, never sings' describes who is *audible*, which is decided by
``chunk.characters`` (issue #6/#33), never by the literal text of ``role`` --
so the #73 finding (a prohibition's tokens carry no weight in the rendered
prompt) does not apply to it and warning here would be a false alarm on the
project's own shipped example."""

_DISPLACEMENT_PATTERN = re.compile(
    r"\b(less|more|increasingly|gradually|growing|fading|slowly)\b", re.IGNORECASE
)
"""Issue #46's endpoint-not-displacement lesson, applied to demeanour text.
'looking a few years younger' is the appearance-field precedent for what a
displacement looks like and how it compounds on the chained I2V path, where
each chunk conditions on its own predecessor's output; 'increasingly grim' is
the same shape for demeanour."""


def _warn_if_prohibition(owner: str, field_label: str, text: str) -> None:
    """Issue #73: warn (never refuse -- false positives here cost nothing but
    a log line) when ``role`` or ``demeanour`` text reads as a prohibition.

    Measured, not guessed: the corrected ``role`` "...weathered, patient and
    unhurried, never holding anything" was in force for the entire "Deathless"
    render and rendered a bass guitar into Jan's hands twice anyway, because
    the only tokens a diffusion prompt actually sees in that phrase are
    'holding' and 'anything'. Nothing warned that the fix did not work: this
    closes that gap at the next config load, not after the next full render.
    """
    if not _PROHIBITION_PATTERN.search(text) or _VOCAL_EXCEPTION_PATTERN.search(text):
        return
    logger.warning(
        "%s (%s) reads as a prohibition: %r. This project measured that a prohibition "
        "is not enforceable in a diffusion prompt (issue #73) -- the corrected role "
        "'...never holding anything' rendered a bass guitar into the same hands twice "
        "anyway, because 'holding'/'anything' are the only tokens actually present. "
        "Say what IS true instead of what is not (e.g. 'empty-handed, hands at his "
        "sides' rather than 'never holding anything'). For a whole-video exclusion, "
        "the render-side `avoid` list is the supported lever, though it shares the "
        "same textual limitation; a shot-plan lint catching a contradicting shot line "
        "is the durable fix (see shot_plan.py).",
        owner,
        field_label,
        text,
    )


def _warn_if_displacement(owner: str, field_label: str, text: str) -> None:
    """Issue #74/#46: warn when demeanour text names a displacement rather
    than an endpoint -- the same compounding risk ``appearance`` already
    documents, applied to the new field before a render ever exercises it."""
    if not _DISPLACEMENT_PATTERN.search(text):
        return
    logger.warning(
        "%s (%s) reads as a displacement, not an endpoint: %r. On the chained I2V "
        "path each chunk conditions on the PREVIOUS chunk's own output, so a "
        "relative directive re-applies to a frame that already embodies it and "
        "drifts further each time (issue #46, measured on 'looking a few years "
        "younger' compounding across chained chunks). State a fixed point instead "
        "(e.g. 'grave and unsmiling' rather than 'increasingly grim') -- restating "
        "an endpoint against a frame that already looks that way changes nothing, "
        "which is what makes it safe to restate every chunk.",
        owner,
        field_label,
        text,
    )


def _optional_text(entry: dict, key: str) -> str | None:
    """Read an optional free-text field, treating blank as absent.

    An empty string is not direction -- it is an unfilled template -- and
    composing it into every prompt would add a stray separator for nothing.
    """
    value = entry.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        _fail(key, f"must be a string, got {value!r}")
    return value.strip() or None


def _build_cast(raw_cast: object, base_dir: Path) -> dict[str, CastMember]:
    """Build the cast dictionary from the parsed ``[cast.<Name>]`` tables.

    Two passes (issue #89). The first validates each entry's own fields in
    isolation -- unknown keys, a missing ``role``, and (for a plain entry
    that does not set ``voiced_by``) a missing ``image``, exactly as before
    this field existed. A ``voiced_by`` entry is exempt from that last check
    only: it is a *character*, not a performer, and may have no photograph of
    its own.

    The second pass (:func:`_resolve_cast_voicing`) resolves ``voiced_by``
    against the now-complete dict of raw entries rather than inline in this
    loop, because cast entries are parsed in file order and a character's
    ``voiced_by`` may name a performer defined *later* in the file -- a plain
    per-key lookup against the finished dict does not care which came first.
    """
    if isinstance(raw_cast, dict) and raw_cast and all(
        isinstance(v, CastMember) for v in raw_cast.values()
    ):
        # Already-built cast dict, e.g. supplied wholesale via an override.
        return dict(raw_cast)

    if not isinstance(raw_cast, dict) or not raw_cast:
        _fail("cast", "config must define at least one [cast.<Name>] entry")

    raw_entries: dict[str, dict[str, object]] = {}
    for name, entry in raw_cast.items():  # type: ignore[union-attr]
        if not isinstance(entry, dict):
            _fail(f"cast.{name}", "must be a table with 'role' and 'image' keys")
        unknown = sorted(set(entry) - CAST_KEYS)
        if unknown:
            logger.error(
                "[cast.%s] contains unknown key(s): %s. Valid keys are %s.",
                name,
                ", ".join(unknown),
                ", ".join(sorted(CAST_KEYS)),
            )
            _fail(
                f"cast.{name}",
                f"unknown key(s): {', '.join(unknown)} (typo?). "
                f"Valid keys are: {', '.join(sorted(CAST_KEYS))}",
            )
        role = entry.get("role")
        image = entry.get("image")
        voiced_by = _optional_text(entry, "voiced_by")
        if not role:
            _fail(f"cast.{name}.role", "missing required 'role'")
        if not image and not voiced_by:
            _fail(f"cast.{name}.image", "missing required 'image'")
        _warn_if_prohibition(f"cast.{name}", "role", role)
        member_demeanour = _optional_text(entry, "demeanour")
        if member_demeanour:
            _warn_if_prohibition(f"cast.{name}", "demeanour", member_demeanour)
            _warn_if_displacement(f"cast.{name}", "demeanour", member_demeanour)

        # Issue #56: synthetic/origin. A voiced_by entry with no image of its
        # own has no photo that is its own to call real or invented -- it is
        # about to inherit the performer's photo below, and it inherits that
        # photo's synthetic/origin facts along with it (in
        # _resolve_cast_voicing). Setting either explicitly here would be a
        # claim about a photo this entry does not have, so it is refused now,
        # before we even know who voiced_by names -- this check needs nothing
        # but the entry's own fields, the same way the image-required check
        # above does.
        synthetic_present = "synthetic" in entry
        origin_present = "origin" in entry
        if voiced_by is not None and not image and (synthetic_present or origin_present):
            _fail(
                f"cast.{name}",
                f"sets {'synthetic' if synthetic_present else 'origin'} but has no image "
                f"of its own -- it falls back to {voiced_by!r}'s photo (issue #89), so it "
                f"inherits that photo's synthetic/origin facts automatically and must not "
                f"restate or contradict them (issue #56). Give cast.{name} its own image "
                f"to describe a different photo, or remove synthetic/origin here.",
            )

        synthetic = entry.get("synthetic", False)
        if synthetic_present and not isinstance(synthetic, bool):
            _fail(f"cast.{name}.synthetic", f"must be a boolean (true/false), got {synthetic!r}")

        origin = _build_cast_origin(name, entry["origin"]) if origin_present else None
        if synthetic and origin is None:
            _fail(
                f"cast.{name}.synthetic",
                f"is true but [cast.{name}.origin] is missing -- an invented character "
                "needs its provenance recorded (issue #56): model, prompt, seed and created",
            )
        if origin is not None and not synthetic:
            _fail(
                f"cast.{name}.origin",
                f"is set but cast.{name}.synthetic is not true -- an origin on a real "
                f"person's photo is a contradiction (issue #56). Set synthetic = true, or "
                f"remove [cast.{name}.origin].",
            )

        raw_entries[name] = {
            "role": role,
            "image": image,
            "appearance": _optional_text(entry, "appearance"),
            "demeanour": member_demeanour,
            "voiced_by": voiced_by,
            "synthetic": bool(synthetic),
            "origin": origin,
        }
    return _resolve_cast_voicing(raw_entries, base_dir)


def _resolve_cast_voicing(
    raw_entries: dict[str, dict[str, object]], base_dir: Path
) -> dict[str, CastMember]:
    """Second pass: resolve ``voiced_by`` against the completed dict of raw
    cast entries and build the real :class:`CastMember` objects (issue #89).

    Refuses, naming issue #89 in every message:

    * ``voiced_by`` naming an entry that is not in the cast;
    * ``voiced_by`` naming the entry itself;
    * ``voiced_by`` naming an entry that itself sets ``voiced_by`` -- no
      chains, the recurrence-relation hazard CLAUDE.md warns of under
      "Chained rendering makes every per-chunk instruction a recurrence
      relation".

    An explicit ``image`` always wins over inheritance. Every entry that does
    NOT set ``voiced_by`` was already required to have its own image in the
    first pass, so by the time a character's inheritance is resolved here,
    the performer it names is guaranteed to already have a real path -- this
    holds regardless of which of the two was written first in the file.

    Issue #56: when an entry's ``image`` falls back to its performer's, its
    ``synthetic``/``origin`` fall back with it -- the entry is now showing
    exactly the performer's photo, so whatever is true of that photo (real
    or invented, and by whom) is true of this entry's use of it too. Pass 1
    already refused this entry setting either explicitly in that case, so
    there is nothing to reconcile here, only to copy: the performer's own
    raw ``synthetic``/``origin`` are self-contained (a performer cannot
    itself set ``voiced_by``, so they were never subject to this same
    inheritance), regardless of which of the two names came first in the
    file.
    """
    cast: dict[str, CastMember] = {}
    for name, raw in raw_entries.items():
        voiced_by = raw["voiced_by"]
        image = raw["image"]
        synthetic = raw["synthetic"]
        origin = raw["origin"]
        if voiced_by is not None:
            if voiced_by == name:
                _fail(
                    f"cast.{name}.voiced_by",
                    f"names itself, {voiced_by!r} -- voiced_by must name a "
                    "different cast member (issue #89)",
                )
            target = raw_entries.get(voiced_by)
            if target is None:
                _fail(
                    f"cast.{name}.voiced_by",
                    f"names {voiced_by!r}, which is not a cast member (issue #89); "
                    f"known cast members: {sorted(raw_entries)}",
                )
            if target["voiced_by"] is not None:
                _fail(
                    f"cast.{name}.voiced_by",
                    f"names {voiced_by!r}, which itself sets voiced_by="
                    f"{target['voiced_by']!r} -- chains of voiced_by are not "
                    "supported (issue #89)",
                )
            if not image:
                image = target["image"]
                synthetic = target["synthetic"]
                origin = target["origin"]
        cast[name] = CastMember(
            name=name,
            role=raw["role"],
            image=_resolve_path(image, base_dir),
            appearance=raw["appearance"],
            demeanour=raw["demeanour"],
            voiced_by=voiced_by,
            synthetic=synthetic,
            origin=origin,
        )
    return cast


_TOP_LEVEL_KEYS = frozenset(f.name for f in dc_fields(RunConfig))
"""Valid top-level config keys, derived from :class:`RunConfig` so it cannot
drift as fields are added. Used only to tell a *misplaced* setting apart from
a plain typo when reporting an unknown ``[hardware]`` key."""

FACE_TREATMENTS = frozenset({"flattering", "realistic"})
DEFAULT_FACE_TREATMENT = "flattering"
"""Issue #62. The default is what ``final_v10`` -- the current keeper -- was
rendered with, so an existing config keeps rendering what it always did."""

REALISM_LORA = "h3-realism-people-t2v-i2v-r2v.safetensors"
REALISM_LORA_STRENGTH = 0.8
REALISM_LORA_TRIGGER = "r34l1sm"
"""What ``face_treatment = "realistic"`` selects, all overridable.

0.8 rather than the model card's intended 1.0: measured on the v10 A/B, this
is the strength that showed a clear improvement in faces at ~1.5% wall clock.
1.0 is untried here. Provenance for the file itself -- source, licence,
sha256 and its training caveat -- lives in
``workflow_graph.KNOWN_LORAS``."""

ALIGNMENT_OVERRIDE_KEYS = frozenset({"segment_index", "start", "end", "reason"})
"""Every key an ``[[alignment_override]]`` table may contain. Closed for the
same reason :data:`HARDWARE_KEYS` is, and with a sharper edge: these tables
conventionally sit at the *end* of a run config, so they are what a bare key
appended to the file binds to."""

HARDWARE_KEYS = frozenset(
    {"name", "vram_gb", "min_chunk_seconds", "max_chunk_seconds", "recommended_nodes"}
)
"""Every key a ``[hardware]`` table may contain. Closed set, deliberately.

TOML assigns a bare key to whichever table precedes it, so a *top-level*
setting written below ``[hardware]`` silently becomes ``hardware.<key>``. That
is not hypothetical: ``examples/first-run.toml`` shipped with six settings
below the table -- including the 864x480 that was the entire point of the file
-- so every copy of it rendered at 1344x768 and took 3x as long as advertised,
with nothing to indicate anything was wrong. Validating against a closed set
turns that into a loud failure naming the key.
"""


def _warn_on_face_treatment_conflict(
    face_treatment: str, values: dict, merged: dict
) -> None:
    """Say once, where the decision is made, that a realism adapter and an
    appearance direction can pull against each other (issue #62).

    Measured on the v10 A/B rather than reasoned about. Derek, watching it:
    "The LoRA is definitely making faces more realistic, but in this
    PARTICULAR case, it is fighting against the AI age reductions."

    A *warning*, and deliberately not a keyword check on the adjectives.
    Appearance direction is not inherently flattering -- "weathered,
    unslept, badly lit" is appearance direction a realism adapter agrees
    with -- so scanning for "flattering" words would be exactly the kind of
    guess this project has already learned loses to structure. What is
    knowable here is only that both signals are present and that they
    *can* conflict; which way this song wants it is the author's call, which
    is the whole point of the flag.
    """
    if face_treatment != "realistic":
        return
    sources = []
    if merged.get("global_appearance"):
        sources.append("global_appearance")
    if any(
        isinstance(entry, dict) and entry.get("appearance")
        for entry in (merged.get("cast") or {}).values()
    ):
        sources.append("cast appearance")
    if not sources:
        return
    logger.warning(
        'face_treatment = "realistic" and %s are both set, and they can pull in opposite '
        "directions: the adapter renders real skin and real age, while appearance "
        "direction asking for a flattering or younger look argues against it, and the "
        "stronger signal wins without saying so. Measured on a real A/B (issue #62). "
        "Fine if the direction is *not* flattering -- 'weathered, unslept' agrees with "
        "the adapter -- but worth a look before spending a full render on it.",
        " and ".join(sources),
    )


def _build_hardware(raw_hardware: object) -> HardwareProfile:
    if isinstance(raw_hardware, HardwareProfile):
        return raw_hardware
    if not isinstance(raw_hardware, dict):
        _fail("hardware", "must be a [hardware] table")

    unknown = sorted(set(raw_hardware) - HARDWARE_KEYS)  # type: ignore[arg-type]
    if unknown:
        misplaced = [k for k in unknown if k in _TOP_LEVEL_KEYS]
        logger.error(
            "[hardware] contains unknown key(s): %s. Valid keys are %s.%s",
            ", ".join(unknown),
            ", ".join(sorted(HARDWARE_KEYS)),
            (
                f" {', '.join(misplaced)} is a top-level setting -- in TOML a bare key "
                "belongs to whichever table precedes it, so it must be moved ABOVE the "
                "[hardware] header to take effect."
                if misplaced
                else ""
            ),
        )
        hint = (
            f"; {', '.join(misplaced)} is a top-level setting and must be moved ABOVE "
            "the [hardware] table header to take effect (in TOML a bare key belongs to "
            "whichever table precedes it)"
            if misplaced
            else " (typo?)"
        )
        _fail(
            "hardware",
            f"unknown key(s) in the [hardware] table: {', '.join(unknown)}. "
            f"Valid keys are: {', '.join(sorted(HARDWARE_KEYS))}{hint}",
        )

    name = raw_hardware.get("name")  # type: ignore[union-attr]
    vram_gb = raw_hardware.get("vram_gb")  # type: ignore[union-attr]
    if not name:
        _fail("hardware.name", "missing required 'name'")
    if vram_gb is None:
        _fail("hardware.vram_gb", "missing required 'vram_gb'")

    kwargs: dict[str, object] = {"name": name, "vram_gb": float(vram_gb)}  # type: ignore[arg-type]
    if "min_chunk_seconds" in raw_hardware:  # type: ignore[operator]
        kwargs["min_chunk_seconds"] = float(raw_hardware["min_chunk_seconds"])  # type: ignore[index]
    if "max_chunk_seconds" in raw_hardware:  # type: ignore[operator]
        kwargs["max_chunk_seconds"] = float(raw_hardware["max_chunk_seconds"])  # type: ignore[index]
    if "recommended_nodes" in raw_hardware:  # type: ignore[operator]
        kwargs["recommended_nodes"] = tuple(raw_hardware["recommended_nodes"])  # type: ignore[index]
    return HardwareProfile(**kwargs)  # type: ignore[arg-type]


def _positive_number(merged: dict, key: str, default: float) -> float:
    """Read an optional strictly-positive numeric knob."""
    if key not in merged or merged[key] is None:
        return default
    try:
        value = float(merged[key])  # type: ignore[arg-type]
    except (TypeError, ValueError):
        _fail(key, f"must be a number, got {merged[key]!r}")
    if value <= 0:
        _fail(key, f"must be greater than zero, got {value}")
    return value


def _share(merged: dict, key: str, default: float) -> float:
    """Read an optional fraction in ``(0, 1]``."""
    value = _positive_number(merged, key, default)
    if value > 1:
        _fail(key, f"must be at most 1 (a share of words), got {value}")
    return value


def _positive_int(merged: dict, key: str, default: int) -> int:
    if key not in merged or merged[key] is None:
        return default
    if isinstance(merged[key], bool) or not isinstance(merged[key], int):
        _fail(key, f"must be an integer, got {merged[key]!r}")
    value = int(merged[key])  # type: ignore[arg-type]
    if value < 1:
        _fail(key, f"must be at least 1, got {value}")
    return value


H3_DIMENSION_STEP = 32
"""H3's declared ``width``/``height`` grid (``docs/h3-node-schema.md``:
min 32, max 16384, step 32, from a live ``/object_info`` dump)."""

H3_DIMENSION_MIN = 32
H3_DIMENSION_MAX = 16384


def _render_dimensions(merged: dict) -> tuple[int | None, int | None]:
    """Resolve the optional per-run render resolution.

    Both fields must be given together. A width without a height is not a
    partial override -- it silently changes the aspect ratio of every shot in
    the run against whatever height the template happens to carry, which is
    the kind of thing nobody notices until the whole render is done.
    """
    width = merged.get("render_width")
    height = merged.get("render_height")

    if width is None and height is None:
        return None, None
    if width is None or height is None:
        missing = "render_height" if width is not None else "render_width"
        _fail(
            missing,
            "render_width and render_height must be set together -- setting only one "
            "changes the aspect ratio of every shot against the template's other "
            f"dimension (got render_width={width!r}, render_height={height!r})",
        )

    return _h3_dimension(merged, "render_width"), _h3_dimension(merged, "render_height")


def _h3_dimension(merged: dict, key: str) -> int:
    value = merged[key]
    if isinstance(value, bool) or not isinstance(value, int):
        _fail(key, f"must be an integer, got {value!r}")
    if not (H3_DIMENSION_MIN <= value <= H3_DIMENSION_MAX):
        _fail(
            key,
            f"must be between {H3_DIMENSION_MIN} and {H3_DIMENSION_MAX}, got {value}",
        )
    if value % H3_DIMENSION_STEP:
        _fail(
            key,
            f"must be a multiple of {H3_DIMENSION_STEP} (H3's declared dimension grid); "
            f"got {value}. The nearest valid values are "
            f"{value - value % H3_DIMENSION_STEP} and "
            f"{value - value % H3_DIMENSION_STEP + H3_DIMENSION_STEP}",
        )
    return int(value)


def _build_diarization_speakers(
    merged: dict, cast: Mapping[str, CastMember]
) -> dict[str, str] | None:
    """Validate ``[diarization_speakers]`` into a label -> cast-name mapping.

    Issue #101. Every value is checked against ``cast`` here rather than at use
    time, for the reason every other anchor in this project is checked at load:
    a typo attributes a whole verse to a character that does not exist, and the
    symptom arrives in Stage 2b as a missing reference photo, minutes in.
    """
    raw = merged.get("diarization_speakers")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        _fail(
            "diarization_speakers",
            f"must be a table of speaker label -> cast name, got {type(raw).__name__}. "
            'Write it as [diarization_speakers] with lines like SPEAKER_00 = "Dianne"',
        )
    mapping: dict[str, str] = {}
    for label, value in raw.items():
        # Issue #127: several names, for a cluster that is the duet texture,
        # spelled as a level-2 tag ("A & B", split exactly as the lyrics parser
        # splits one) or as a TOML list. Stored in the lyrics spelling so the
        # value stays a str and a one-name mapping is unchanged.
        if isinstance(value, list):
            names = value
        elif isinstance(value, str):
            names = [part.strip() for part in value.split("&")]
        else:
            names = [value]
        if (
            not names
            or any(not isinstance(name, str) or not name.strip() for name in names)
            or len(set(names)) != len(names)
        ):
            _fail(
                "diarization_speakers",
                f"speaker {label!r} must map to a non-empty cast member name, or several "
                f'as "A & B" or ["A", "B"] with none empty or repeated, got {value!r}',
            )
        for name in names:
            if name not in cast:
                _fail(
                    "diarization_speakers",
                    f"speaker {label!r} maps to {name!r}, which is not in [cast] "
                    f"(known: {sorted(cast)}). Diarization writes this name into the same "
                    "field a [Name: Role] tag writes, so an unknown name is the same defect "
                    "as a typo in the lyrics file -- caught here rather than in Stage 2b",
                )
        mapping[str(label)] = " & ".join(names)
    return mapping


def _validate_diarization(values: dict) -> None:
    """Refuse ``diarize = true`` without a stem; warn about an inert mapping.

    The refusal is the load-bearing half. The design this implements
    (``docs/design-multi-vocalist.md``) names diarizing the full mix as the
    thing that made the feature not worth attempting -- a voice-like lead synth
    is indistinguishable from a singer there -- so a run that asks for
    diarization with no isolated stem is asking for a measurement nobody should
    act on, and getting one anyway is worse than being told no.
    """
    if values["diarize"] and values["vocal_stem"] is None:
        raise ConfigError(
            "diarize = true requires vocal_stem: diarization runs on the ISOLATED VOCAL "
            "STEM, never the full mix, where a voice-like lead synth clusters as a singer "
            "(issue #101). Produce one off the render path -- python -m demucs "
            "--two-stems=vocals -o stems/ audio/master.wav -- listen to it, then point "
            "vocal_stem at stems/htdemucs/master/vocals.wav. See "
            "docs/vocal-stem-workflow.md"
        )
    if values["diarization_speakers"] and not values["diarize"]:
        logger.warning(
            "diarization_speakers maps %d speaker cluster(s) but diarize is false, so the "
            "mapping is inert and this run uses the manual [Name: Role] tags only (issue "
            "#101)",
            len(values["diarization_speakers"]),
        )
    if values["diarize"] and not values["diarization_speakers"]:
        logger.warning(
            "diarize = true with no [diarization_speakers] mapping: diarization yields "
            "clusters, never names, so nothing will be assigned this run. That is the "
            "intended first pass -- read the cluster table it logs (duration, turn count, "
            "first onset, an example lyric per cluster), listen, and write the mapping."
        )


def _flag(merged: dict, key: str, default: bool) -> bool:
    if key not in merged or merged[key] is None:
        return default
    if not isinstance(merged[key], bool):
        _fail(key, f"must be a boolean, got {merged[key]!r}")
    return bool(merged[key])


def _validate_file(field_name: str, path: Path) -> None:
    if not path.exists():
        _fail(field_name, f"file does not exist: {path}")
    if not path.is_file():
        _fail(field_name, f"path exists but is not a file: {path}")
    if not os.access(path, os.R_OK):
        _fail(field_name, f"file is not readable: {path}")


def _validate_url(field_name: str, url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        _fail(field_name, f"not a well-formed http(s) URL: {url!r}")


def _ensure_dir(field_name: str, path: Path) -> None:
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.exception("Failed to create output directory for field=%s: %s", field_name, path)
        raise ConfigError(f"{field_name}: could not create directory {path} ({exc})") from exc


def lipsync_settings(config: RunConfig) -> LipSyncSettings:
    """The backend/tier decision this config makes, as ``lipsync.py`` reads it."""
    return LipSyncSettings(
        backend=config.lipsync_backend,
        tier=config.quality_tier,
        h3_authorization_file=config.h3_authorization_file,
        local_draft_model=config.local_draft_model,
    )


def _validate_lipsync(config: RunConfig) -> None:
    """The backend lock, at load: a locked ``local_h3``, an un-integrated
    ``local_draft``, or a ``final`` tier on a local backend all fail here,
    before Stage 1 runs. (Chained I2V on the hosted backend is refused where
    the backend is built, in ``cli.run_pipeline`` -- still before any GPU or
    API time, but after the config tests that exercise ``i2v_continuity``
    against the ComfyUI graph have loaded.)"""
    try:
        validate_settings(lipsync_settings(config))
    except LipSyncError as exc:
        logger.error("lipsync backend refused at config load: %s", exc)
        raise ConfigError(str(exc)) from exc


def _validate(config: RunConfig) -> None:
    _validate_lipsync(config)
    _validate_file("master_audio", config.master_audio)
    _validate_file("lyrics_file", config.lyrics_file)

    for name, member in config.cast.items():
        _validate_file(f"cast.{name}.image", member.image)

    if config.default_lead_vocalist not in config.cast:
        _fail(
            "default_lead_vocalist",
            f"{config.default_lead_vocalist!r} is not a key in the cast dictionary "
            f"(known cast members: {sorted(config.cast)})",
        )

    _validate_url("comfyui_url", config.comfyui_url)
    _validate_file("workflow_template", config.workflow_template)

    _ensure_dir("chunks_dir", config.chunks_dir)
    _ensure_dir("final_video_dir", config.final_video_dir)

    # Issue #66: a segment's own three files, validated exactly like the
    # song's. A missing prologue recording found here costs nothing; found
    # after custody is taken it costs the card.
    for segment in config.segments:
        _validate_file(f"segment.{segment.name}.audio", segment.audio)
        _validate_file(f"segment.{segment.name}.script", segment.script)
        if segment.shot_plan is not None:
            _validate_file(f"segment.{segment.name}.shot_plan", segment.shot_plan)
        if segment.audio == config.master_audio:
            _fail(
                f"segment.{segment.name}.audio",
                "is the song's own master_audio. A segment is a SECOND timeline with its "
                "own recording; pointing it at the master would render the whole song "
                "twice and concatenate both copies.",
            )

    if config.boundary_overrun and config.i2v_continuity:
        # Issue #100 x issue #12. On the chained path a chunk's identity
        # conditioning is its predecessor's ACTUAL last frame
        # (``continuity.extract_last_frame`` probes the file and never trusts
        # a requested length, by design). With an overrun that frame is in the
        # discarded region -- up to 0.708 s past where this chunk begins -- so
        # every chain would be seeded from footage nobody will ever see,
        # silently, with the project's own "the seed frame IS the identity
        # conditioning" invariant quietly pointing at the wrong frame.
        #
        # Refused at config load rather than degraded at render time, the same
        # split #49 draws: the expensive mistake is discovering it hours in,
        # and threading "keep only N frames" through chaining is real work
        # that should be done when somebody wants both, not guessed at now.
        _fail(
            "boundary_overrun",
            "cannot be combined with i2v_continuity: a chained chunk's identity "
            "conditioning is its predecessor's last RENDERED frame, which with an "
            "overrun sits in the frames Stage 5 discards -- so every chain would be "
            "seeded from footage that is never shown, and nothing downstream could "
            "tell (issues #100, #12, #47). Turn one of the two off",
        )

    if config.prompt_format == "structured" and config.i2v_continuity:
        # Issue #99 x issue #12: the structured grammar names <Picture k> for
        # every staged reference photo, and MiniMaxH3ImageToVideo has no
        # ref_images input -- a chained chunk would be routed to pictures it
        # is never given. Refused here, like boundary_overrun, rather than
        # discovered hours in.
        _fail(
            "prompt_format",
            "= 'structured' cannot be combined with i2v_continuity: the grammar binds "
            "each <Picture k> to a staged reference photo and the chained graph has no "
            "reference images at all (issues #99, #12). Turn one of the two off",
        )

    if config.i2v_continuity and config.i2v_workflow_template is None:
        _fail(
            "i2v_workflow_template",
            "required when i2v_continuity is enabled: the I2V path is a separate "
            "authored workflow template (MiniMaxH3ImageToVideo), not a mutation "
            "of the reference-to-video one",
        )
    if config.i2v_workflow_template is not None:
        _validate_file("i2v_workflow_template", config.i2v_workflow_template)

    if config.i2v_min_seed_face_similarity is not None:
        # Issue #49: recognition was explicitly requested. Refuse loudly and
        # early rather than silently degrade to detection-only at render time
        # -- that would hand the operator a weaker guard than they asked for
        # while reporting success, hours into a run this same stat() call
        # could have caught for free.
        recognition_model = resolve_recognition_model_path()
        if not recognition_model.exists():
            _fail(
                "i2v_min_seed_face_similarity",
                f"is set to {config.i2v_min_seed_face_similarity!r}, which requires the "
                f"SFace face-recognition model, but it is not present at "
                f"{recognition_model}. It is deliberately NOT committed to this "
                f"repository (issue #49, ~38.7 MB -- see docs/seed-face-recognition.md): "
                f"fetch it from {RECOGNITION_MODEL_SOURCE} (sha256 "
                f"{RECOGNITION_MODEL_SHA256}) and place it at that path, or unset "
                "i2v_min_seed_face_similarity to render with the detection-only gate "
                "instead",
            )


def load_config(path: Path, **overrides: object) -> RunConfig:
    """Load, merge overrides onto, and validate a run config TOML file.

    ``overrides`` beat file values and must be named after :class:`RunConfig`
    fields (this is how a CLI's ``--comfyui-url``-style flags plug in).
    Raises :class:`ConfigError` -- logged via ``logger.error``/``logger.exception``
    before raising -- for any parse or validation failure.
    """
    path = Path(path)
    raw = _read_toml(path)
    base_dir = path.parent.resolve()

    unknown = set(overrides) - _ALLOWED_OVERRIDE_KEYS
    if unknown:
        _fail("overrides", f"unknown override key(s): {sorted(unknown)}")

    merged: dict[str, object] = dict(raw)
    merged.update(overrides)

    values: dict[str, object] = {}

    # Issue #55: resolve cinematography_profile before any look field
    # (cinematography, face_treatment, lora*) is read below, so a value the
    # profile supplies can fill an unset field without disturbing the order
    # those fields are already read in.
    profile_value = merged.get("cinematography_profile")
    profile: Profile | None
    if isinstance(profile_value, Profile):
        profile = profile_value
    elif profile_value:
        try:
            profile = load_profile(_resolve_path(profile_value, base_dir))
        except (ProfileError, OSError) as exc:
            logger.exception("Failed to load cinematography_profile %s", profile_value)
            raise ConfigError(f"cinematography_profile: {exc}") from exc
    else:
        profile = None

    effective, overridden = resolve_look(profile, merged)
    if profile is not None:
        inherited = tuple(
            field
            for field in PROFILE_LOOK_FIELDS
            if field in profile.values and merged.get(field) is None
        )
        for field in inherited:
            merged[field] = effective[field]
        logger.info(
            "cinematography_profile %s v%d (%s): inherited %s; run config overrides %s",
            profile.name,
            profile.version,
            profile.path,
            inherited,
            overridden,
        )
    values["cinematography_profile"] = profile
    values["cinematography_profile_overrides"] = overridden

    for key in _SCALAR_FIELDS:
        values[key] = _require(merged, key)

    values["comfyui_url"] = merged.get("comfyui_url") or DEFAULT_COMFYUI_URL

    for key in _PATH_FIELDS:
        values[key] = _resolve_path(_require(merged, key), base_dir)

    values["cast"] = _build_cast(merged.get("cast"), base_dir)
    values["hardware"] = _build_hardware(_require(merged, "hardware"))

    values["watchdog_timeout_seconds"] = _positive_number(merged, "watchdog_timeout_seconds", 900.0)
    values["max_render_attempts"] = _positive_int(merged, "max_render_attempts", 3)
    values["retry_backoff_seconds"] = _positive_number(merged, "retry_backoff_seconds", 5.0)
    values["min_free_disk_gb"] = _positive_number(merged, "min_free_disk_gb", 20.0)
    values["min_free_vram_gb"] = _positive_number(merged, "min_free_vram_gb", 16.0)
    values["render_width"], values["render_height"] = _render_dimensions(merged)
    values["instrumental_coverage"] = _flag(merged, "instrumental_coverage", True)
    values["boundary_overrun"] = _flag(merged, "boundary_overrun", False)
    values["phrase_aware_slicing"] = _flag(merged, "phrase_aware_slicing", False)
    values["check_join_words"] = _flag(merged, "check_join_words", False)
    values["join_check_model_size"] = str(merged.get("join_check_model_size") or "base")
    values["join_check_language"] = str(merged.get("join_check_language", "en")) or None
    values["silent_output"] = _flag(merged, "silent_output", False)
    values["duration_tolerance_seconds"] = _positive_number(
        merged, "duration_tolerance_seconds", DEFAULT_DURATION_TOLERANCE_SECONDS
    )
    values["subtitles"] = _flag(merged, "subtitles", False)
    values["i2v_continuity"] = _flag(merged, "i2v_continuity", False)
    values["lipsync_backend"] = str(merged.get("lipsync_backend") or "minimax_api")
    values["quality_tier"] = str(merged.get("quality_tier") or "draft")
    auth_file = merged.get("h3_authorization_file")
    values["h3_authorization_file"] = (
        _resolve_path(auth_file, base_dir) if auth_file not in (None, "") else None
    )
    draft_model = merged.get("local_draft_model")
    values["local_draft_model"] = str(draft_model) if draft_model not in (None, "") else None
    values["resume_ignore_prompt_changes"] = _flag(merged, "resume_ignore_prompt_changes", False)
    values["resume_require_same_stack"] = _flag(merged, "resume_require_same_stack", False)
    values["strict_alignment"] = _flag(merged, "strict_alignment", False)
    values["timing_unverified_share"] = _share(
        merged, "timing_unverified_share", TIMING_UNVERIFIED_SHARE
    )

    model_size = merged.get("alignment_model_size", DEFAULT_ALIGNMENT_MODEL_SIZE)
    if model_size not in ALIGNMENT_MODEL_SIZES:
        raise ConfigError(
            f"alignment_model_size must be one of {sorted(ALIGNMENT_MODEL_SIZES)}; got "
            f"{model_size!r}. Caught here because the alternative is a failure from "
            "inside stable-ts after the weights download, minutes into Stage 1"
        )
    values["alignment_model_size"] = model_size
    values["refine_spine_onsets"] = _flag(merged, "refine_spine_onsets", False)
    placement = merged.get("counterpoint_placement", "proportional")
    if placement not in COUNTERPOINT_PLACEMENTS:
        raise ConfigError(
            f"counterpoint_placement must be one of {list(COUNTERPOINT_PLACEMENTS)}; got "
            f"{placement!r}"
        )
    values["counterpoint_placement"] = placement
    values["release_vram_between_chunks"] = _flag(merged, "release_vram_between_chunks", True)
    values["acknowledge_unproven_envelope"] = _flag(
        merged, "acknowledge_unproven_envelope", False
    )
    between_chunk_floor = merged.get("between_chunk_min_free_vram_gb")
    values["between_chunk_min_free_vram_gb"] = (
        _positive_number(merged, "between_chunk_min_free_vram_gb", 0.0)
        if between_chunk_floor is not None
        else None
    )
    raw_overrides = merged.get("alignment_override", [])
    if not isinstance(raw_overrides, list):
        raise ConfigError(
            f"alignment_override must be [[alignment_override]] tables, got "
            f"{type(raw_overrides).__name__}"
        )
    parsed_overrides = []
    for i, raw in enumerate(raw_overrides):
        # Issue #63: closed set, for exactly the reason HARDWARE_KEYS is one.
        # TOML binds a bare key to whichever table precedes it, and these
        # tables sit at the END of every real run config -- so a top-level
        # setting appended to the file lands in here and is silently dropped.
        # Not hypothetical: issue #62's A/B was built with `lora` appended
        # below them, and both arms of the experiment loaded identically.
        if isinstance(raw, dict):
            unknown = sorted(set(raw) - ALIGNMENT_OVERRIDE_KEYS)
            if unknown:
                misplaced = [k for k in unknown if k in _TOP_LEVEL_KEYS]
                logger.error(
                    "[[alignment_override]] #%d contains unknown key(s): %s. Valid keys "
                    "are %s.%s",
                    i,
                    ", ".join(unknown),
                    ", ".join(sorted(ALIGNMENT_OVERRIDE_KEYS)),
                    (
                        f" {', '.join(misplaced)} is a top-level setting -- in TOML a bare "
                        "key belongs to whichever table precedes it, so it must be moved "
                        "ABOVE the first table, not appended to the end of the file."
                        if misplaced
                        else ""
                    ),
                )
                raise ConfigError(
                    f"[[alignment_override]] #{i} contains unknown key(s): "
                    f"{', '.join(unknown)}"
                    + (
                        f" -- {', '.join(misplaced)} is a top-level setting that TOML has "
                        "bound to this table; move it above the first table"
                        if misplaced
                        else " (typo?)"
                    )
                )
        try:
            segment_index = raw["segment_index"]
            start = raw["start"]
            end = raw["end"]
            reason = raw["reason"]
        except (KeyError, TypeError) as exc:
            raise ConfigError(
                f"alignment_override #{i} needs segment_index, start, end and reason "
                f"(reason is mandatory: an unexplained pin is indistinguishable from a "
                f"stale one after the next lyrics edit): {exc}"
            ) from exc
        if (
            isinstance(segment_index, bool)
            or not isinstance(segment_index, int)
            or segment_index < 0
        ):
            raise ConfigError(
                f"alignment_override #{i}: segment_index must be a non-negative integer, "
                f"got {segment_index!r}"
            )
        if not isinstance(start, (int, float)) or not isinstance(end, (int, float)) or end <= start:
            raise ConfigError(
                f"alignment_override #{i}: start/end must be numbers with start < end, "
                f"got {start!r}..{end!r}"
            )
        if not isinstance(reason, str) or not reason.strip():
            raise ConfigError(f"alignment_override #{i}: reason must be a non-empty string")
        parsed_overrides.append(
            AlignmentOverride(
                segment_index=segment_index, start=float(start), end=float(end),
                reason=reason.strip(),
            )
        )
    values["alignment_overrides"] = tuple(parsed_overrides)

    gain = merged.get("instrumental_audio_gain_db")
    if gain is None:
        values["instrumental_audio_gain_db"] = None
    else:
        if not isinstance(gain, (int, float)) or isinstance(gain, bool):
            raise ConfigError(
                f"instrumental_audio_gain_db must be a number, got {gain!r}"
            )
        if gain > 0:
            raise ConfigError(
                f"instrumental_audio_gain_db must be <= 0 (attenuation only), got "
                f"{gain!r} -- a positive value amplifies the music H3 is lip-syncing "
                "on an instrumental chunk, which is the F26 defect made worse"
            )
        values["instrumental_audio_gain_db"] = float(gain)

    instrumental_shot = merged.get("instrumental_shot_seconds")
    values["instrumental_shot_seconds"] = (
        _positive_number(merged, "instrumental_shot_seconds", 0.0)
        if instrumental_shot is not None
        else None
    )

    values["setting"] = _optional_text(merged, "setting")
    values["global_appearance"] = _optional_text(merged, "global_appearance")
    values["cinematography"] = _optional_text(merged, "cinematography")

    global_demeanour = _optional_text(merged, "global_demeanour")
    if global_demeanour:
        _warn_if_prohibition("run config", "global_demeanour", global_demeanour)
        _warn_if_displacement("run config", "global_demeanour", global_demeanour)
    values["global_demeanour"] = global_demeanour

    raw_avoid = merged.get("avoid", [])
    if raw_avoid is None:
        raw_avoid = []
    if not isinstance(raw_avoid, list):
        raise ConfigError(
            f"avoid must be a list of strings, got {type(raw_avoid).__name__} (issue #73)"
        )
    avoid_items = []
    for i, item in enumerate(raw_avoid):
        if not isinstance(item, str) or not item.strip():
            raise ConfigError(
                f"avoid[{i}] must be a non-empty string, got {item!r} (issue #73)"
            )
        avoid_items.append(item.strip())
    values["avoid"] = tuple(avoid_items)

    # Issue #86: the operator's own settled facts about the song. Validated
    # exactly like `avoid` above -- same shape, same messages -- because it is
    # the same kind of value and a second convention would be one more thing
    # to remember.
    raw_facts = merged.get("song_facts", [])
    if raw_facts is None:
        raw_facts = []
    if not isinstance(raw_facts, list):
        raise ConfigError(
            f"song_facts must be a list of strings, got {type(raw_facts).__name__} "
            "(issue #86)"
        )
    fact_items = []
    for i, item in enumerate(raw_facts):
        if not isinstance(item, str) or not item.strip():
            raise ConfigError(
                f"song_facts[{i}] must be a non-empty string, got {item!r} (issue #86)"
            )
        fact_items.append(item.strip())
    values["song_facts"] = tuple(fact_items)

    # Issue #67: an ordinal, never a float. A number here would imply a
    # resolution no model can act on; the three bands each have a documented
    # meaning something can actually be done with.
    raw_literalness = merged.get("lyric_literalness", DEFAULT_LYRIC_LITERALNESS)
    if raw_literalness is None:
        raw_literalness = DEFAULT_LYRIC_LITERALNESS
    if not isinstance(raw_literalness, str):
        raise ConfigError(
            f"lyric_literalness must be one of {list(LYRIC_LITERALNESS_BANDS)}, got "
            f"{raw_literalness!r} -- it is an ordinal band, not a number: a value like "
            "0.37 implies a precision no model can act on (issue #67)"
        )
    literalness = raw_literalness.strip().lower()
    if literalness not in LYRIC_LITERALNESS_BANDS:
        raise ConfigError(
            f"lyric_literalness must be one of {list(LYRIC_LITERALNESS_BANDS)}, got "
            f"{raw_literalness!r} (issue #67)"
        )
    values["lyric_literalness"] = literalness

    # Issue #99: an enum, normalised the way lyric_literalness is.
    raw_format = merged.get("prompt_format", DEFAULT_PROMPT_FORMAT)
    if not isinstance(raw_format, str) or raw_format.strip().lower() not in PROMPT_FORMATS:
        raise ConfigError(
            f"prompt_format must be one of {list(PROMPT_FORMATS)}, got {raw_format!r} "
            "(issue #99)"
        )
    values["prompt_format"] = raw_format.strip().lower()
    raw_language = merged.get("lyric_language", DEFAULT_LYRIC_LANGUAGE)
    if (
        not isinstance(raw_language, str)
        or not raw_language.strip()
        or any(ch in raw_language for ch in "[]<>")
    ):
        raise ConfigError(
            f"lyric_language must be a plain language name such as 'English', got "
            f"{raw_language!r} -- it is composed inside <d>[...]</d>, so brackets would "
            "break the span (issue #99)"
        )
    values["lyric_language"] = raw_language.strip()

    shot_plan_path = merged.get("shot_plan")
    if shot_plan_path:
        resolved_plan = _resolve_path(shot_plan_path, base_dir)
        _validate_file("shot_plan", resolved_plan)
        values["shot_plan"] = resolved_plan
    else:
        values["shot_plan"] = None

    # Issue #66: second timelines. Parsed here, beside the song's own
    # shot_plan, because a segment is exactly the same three inputs one
    # level down -- and refused at load time for the same reason every other
    # closed key set is: a config error is the cheapest failure there is.
    try:
        values["segments"] = build_segments(
            merged.get("segment"), resolve=lambda value: _resolve_path(value, base_dir)
        )
    except TimelineError as exc:
        logger.exception("Failed to parse [[segment]] tables in %s", path)
        raise ConfigError(str(exc)) from exc

    noise_seed = merged.get("noise_seed", 0)
    if (
        isinstance(noise_seed, bool)
        or not isinstance(noise_seed, int)
        or not (0 <= noise_seed <= MAX_NOISE_SEED)
    ):
        raise ConfigError(
            f"noise_seed must be an integer in 0..{MAX_NOISE_SEED}, got {noise_seed!r} -- "
            "ComfyUI clamps anything else server-side, and a clamped seed means the run "
            "records a seed the render did not use (issue #38)"
        )
    values["noise_seed"] = noise_seed

    # Issue #39: deliberately NOT a path field. clip_name is resolved by
    # ComfyUI inside its own models/text_encoders/ on doris, so resolving it
    # against this config file's directory (as _PATH_FIELDS does) would
    # produce a local path the render host has never seen -- and validating
    # its existence here would refuse every correct value.
    text_encoder = merged.get("text_encoder")
    if text_encoder is not None:
        if not isinstance(text_encoder, str) or not text_encoder.strip():
            raise ConfigError(
                f"text_encoder must be a non-empty string naming a weights file in "
                f"ComfyUI's models/text_encoders/, got {text_encoder!r} (issue #39)"
            )
        if PurePosixPath(text_encoder).is_absolute() or PureWindowsPath(text_encoder).is_absolute():
            raise ConfigError(
                f"text_encoder must be relative to ComfyUI's models/text_encoders/, got the "
                f"absolute path {text_encoder!r} -- ComfyUI joins it under that directory, so "
                "the load would fail on the render host after custody was taken (issue #39)"
            )
        text_encoder = text_encoder.strip()
        logger.info(
            "text_encoder pinned to %s -- overriding whatever CLIPLoader.clip_name the "
            "workflow template(s) name (issue #39)",
            text_encoder,
        )
    values["text_encoder"] = text_encoder

    face_treatment = merged.get("face_treatment", DEFAULT_FACE_TREATMENT)
    if face_treatment not in FACE_TREATMENTS:
        raise ConfigError(
            f"face_treatment must be one of {sorted(FACE_TREATMENTS)}, got "
            f"{face_treatment!r} (issue #62)"
        )
    values["face_treatment"] = face_treatment

    # Issue #62, and a path field for exactly the same non-reason as
    # text_encoder above: lora_name is resolved by ComfyUI inside its own
    # models/loras/ on doris.
    lora = merged.get("lora")
    if lora is None and face_treatment == "realistic":
        # The preset that makes the flag one line instead of four. A default,
        # never a lock -- an explicit `lora` below overrides it untouched.
        lora = REALISM_LORA
        merged.setdefault("lora_strength", REALISM_LORA_STRENGTH)
        merged.setdefault("lora_trigger", REALISM_LORA_TRIGGER)
        logger.info(
            "face_treatment = \"realistic\": using %s at strength %s, trigger %r "
            "(issue #62). Set lora/lora_strength/lora_trigger explicitly to override.",
            REALISM_LORA,
            merged["lora_strength"],
            merged["lora_trigger"],
        )
    if lora is not None:
        if not isinstance(lora, str) or not lora.strip():
            raise ConfigError(
                f"lora must be a non-empty string naming a weights file in ComfyUI's "
                f"models/loras/, got {lora!r} (issue #62)"
            )
        if PurePosixPath(lora).is_absolute() or PureWindowsPath(lora).is_absolute():
            raise ConfigError(
                f"lora must be relative to ComfyUI's models/loras/, got the absolute path "
                f"{lora!r} -- ComfyUI joins it under that directory, so the load would fail "
                "on the render host after custody was taken (issue #62)"
            )
        lora = lora.strip()
    values["lora"] = lora

    lora_strength = merged.get("lora_strength", 1.0)
    if isinstance(lora_strength, bool) or not isinstance(lora_strength, (int, float)):
        raise ConfigError(
            f"lora_strength must be a number, got {lora_strength!r} (issue #62)"
        )
    values["lora_strength"] = float(lora_strength)

    lora_trigger = merged.get("lora_trigger")
    if lora_trigger is not None and (
        not isinstance(lora_trigger, str) or not lora_trigger.strip()
    ):
        raise ConfigError(
            f"lora_trigger must be a non-empty string, got {lora_trigger!r} (issue #62)"
        )
    values["lora_trigger"] = lora_trigger.strip() if lora_trigger else None

    # A trigger word with no adapter behind it is a stray token in all 36
    # prompts that nothing acts on -- and, being first, in the position that
    # most shapes the style. Refuse rather than warn: it is free to catch here
    # and costs a whole render to notice.
    if lora_trigger and not lora:
        raise ConfigError(
            f"lora_trigger={lora_trigger!r} is set but lora is not, so the trigger word "
            "would be composed into every prompt with no adapter to trigger (issue #62)"
        )
    if lora:
        logger.info(
            "LoRA %s pinned at strength %s%s -- spliced into both templates (issue #62)",
            lora,
            values["lora_strength"],
            f", trigger word {values['lora_trigger']!r}" if values["lora_trigger"] else "",
        )
    _warn_on_face_treatment_conflict(face_treatment, values, merged)

    vocal_stem = merged.get("vocal_stem")
    if vocal_stem:
        resolved_stem = _resolve_path(vocal_stem, base_dir)
        _validate_file("vocal_stem", resolved_stem)
        values["vocal_stem"] = resolved_stem
    else:
        values["vocal_stem"] = None

    transcript_file = merged.get("transcript_file")
    if transcript_file:
        resolved_transcript = _resolve_path(transcript_file, base_dir)
        _validate_file("transcript_file", resolved_transcript)
        try:
            transcript_witness.load_transcript(resolved_transcript)
        except transcript_witness.TranscriptError as exc:
            raise ConfigError(f"transcript_file: {exc}") from exc
        values["transcript_file"] = resolved_transcript
    else:
        values["transcript_file"] = None

    values["diarize"] = _flag(merged, "diarize", False)
    values["diarization_speakers"] = _build_diarization_speakers(merged, values["cast"])
    _validate_diarization(values)

    i2v_template = merged.get("i2v_workflow_template")
    values["i2v_workflow_template"] = (
        _resolve_path(i2v_template, base_dir) if i2v_template else None
    )

    reanchor = merged.get("i2v_reanchor_interval")
    if reanchor is not None and (
        isinstance(reanchor, bool) or not isinstance(reanchor, int) or reanchor < 1
    ):
        raise ConfigError(
            f"i2v_reanchor_interval must be an integer >= 1 (or absent to never "
            f"re-anchor), got {reanchor!r}"
        )
    values["i2v_reanchor_interval"] = reanchor

    require_face = merged.get("i2v_require_seed_face", True)
    if not isinstance(require_face, bool):
        raise ConfigError(
            f"i2v_require_seed_face must be true or false, got {require_face!r}"
        )
    values["i2v_require_seed_face"] = require_face

    face_fraction = merged.get("i2v_min_seed_face_fraction", DEFAULT_MIN_FACE_FRACTION)
    if isinstance(face_fraction, bool) or not isinstance(face_fraction, (int, float)):
        raise ConfigError(
            f"i2v_min_seed_face_fraction must be a number, got {face_fraction!r}"
        )
    if not 0.0 < float(face_fraction) < 1.0:
        raise ConfigError(
            f"i2v_min_seed_face_fraction is a FRACTION of the frame area, so it must be "
            f"between 0 and 1 (the calibrated default is "
            f"{DEFAULT_MIN_FACE_FRACTION} = {DEFAULT_MIN_FACE_FRACTION * 100:.2f}%); "
            f"got {face_fraction!r}"
        )
    values["i2v_min_seed_face_fraction"] = float(face_fraction)

    # Issue #49: unset (None) means recognition is OFF -- see the field's own
    # docstring for why that default cannot be the calibrated
    # DEFAULT_MIN_FACE_SIMILARITY. Validated the same shape as the fraction
    # above it, but against a cosine similarity's -1.0..1.0 range rather than
    # a fraction's 0..1.
    face_similarity = merged.get("i2v_min_seed_face_similarity")
    if face_similarity is not None:
        if isinstance(face_similarity, bool) or not isinstance(face_similarity, (int, float)):
            raise ConfigError(
                f"i2v_min_seed_face_similarity must be a number, got {face_similarity!r}"
            )
        if not -1.0 <= float(face_similarity) <= 1.0:
            raise ConfigError(
                f"i2v_min_seed_face_similarity is a cosine similarity, so it must be "
                f"between -1.0 and 1.0 (the calibrated recommendation is "
                f"faces.DEFAULT_MIN_FACE_SIMILARITY = {DEFAULT_MIN_FACE_SIMILARITY} -- see "
                f"docs/seed-face-recognition.md); got {face_similarity!r}"
            )
        face_similarity = float(face_similarity)
    values["i2v_min_seed_face_similarity"] = face_similarity

    chain_scope = merged.get("i2v_chain_scope", "instrumental")
    if chain_scope not in ("instrumental", "all", "none"):
        raise ConfigError(
            f"i2v_chain_scope must be one of 'instrumental', 'all', 'none'; got "
            f"{chain_scope!r}. 'instrumental' chains only where lip-sync is not given up "
            "-- the fl2va path has no audio conditioning (issue #28)"
        )
    values["i2v_chain_scope"] = chain_scope


    run_state_file = merged.get("run_state_file")
    values["run_state_file"] = (
        _resolve_path(run_state_file, base_dir)
        if run_state_file
        else Path(values["chunks_dir"]) / "run_state.json"  # type: ignore[arg-type]
    )

    # Issue #36: same shape, same reason -- --prepare writes this and
    # mvm-webui reads it, so the path has to come from one resolution both
    # of them share rather than from two rules that agree today.
    prepare_report_file = merged.get("prepare_report_file")
    values["prepare_report_file"] = (
        _resolve_path(prepare_report_file, base_dir)
        if prepare_report_file
        else Path(values["chunks_dir"]) / "prepare_report.json"  # type: ignore[arg-type]
    )

    config = RunConfig(**values)  # type: ignore[arg-type]
    _validate(config)

    if config.setting is None:
        logger.warning(
            "No 'setting' in %s: nothing anchors where the video takes place, so each shot's "
            "geography is whatever its own description implies. The first full render walked "
            "out of a British terraced street into a US city park this way. Set e.g. "
            'setting = "London, UK -- contemporary, overcast winter"',
            path,
        )

    logger.info(
        "Loaded run config from %s (cast=%s, default_lead_vocalist=%s, comfyui_url=%s)",
        path,
        sorted(config.cast),
        config.default_lead_vocalist,
        config.comfyui_url,
    )
    return config
