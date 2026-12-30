"""Stage 4/Level 3: fault-tolerant execution state machine (issue #10).

Wraps a ``contracts.ExecutionClient`` (issue #9's ``ComfyUIExecutionClient``,
or any test double) in a retry/backoff/dead-letter loop that renders a whole
run of chunks without ever letting one chunk's failure kill the run:

* **Watchdog.** The wrapped client's WebSocket timeout is configured from
  ``watchdog_timeout_seconds`` at construction time -- issue #9 already
  raises :class:`~music_video_maker.execution.WebSocketTimeoutError` when
  ``recv()`` doesn't hear from ComfyUI in time; this module treats that as
  the watchdog firing. Execution tracking never sleep-polls; the one
  bounded poll in this module is :meth:`ResilientRunner._release_and_wait`'s
  free-VRAM read-back after a between-chunk ``POST /free``, through the
  injectable :data:`Sleeper`, because nothing announces memory coming back.
* **Recovery.** On a transient failure: ``POST /interrupt`` -> ``POST
  /free`` -> backoff (through an injectable :data:`Sleeper`, never a real
  ``time.sleep``) -> retry. A *transport* failure never reaches this path
  unless the render genuinely did not finish: the execution client first
  reconciles against ``/history`` (issue #43), so a chunk ComfyUI completed
  while this side was asleep or disconnected is harvested rather than
  re-rendered. What arrives here is a real failure, wearing the same
  exception type it always did.
* **Classification.** Most execution failures (WS timeout/disconnect, CUDA
  OOM, missing history, bad ``/view`` output) are transient and retried.
  Two failure modes are *not* retried: a
  :class:`~music_video_maker.execution.PromptSubmissionError` carrying
  ``node_errors`` (the graph itself is wrong -- retrying just burns GPU
  hours) and anything that looks like disk-full (ENOSPC / "No space left on
  device" -- doris runs high-90s%% full, per issue #10's comment). Both
  dead-letter the chunk immediately.
* **Dead-letter queue.** After ``max_render_attempts`` a chunk gets a
  ``ChunkResult(status=DEAD_LETTERED, ...)`` recording the real attempt
  count and full error history, and the run moves on to the next chunk.
* **Resume.** ``RunState`` is persisted to ``run_state_file`` after *every*
  chunk, atomically (temp file + ``os.replace``). On ``resume=True``,
  previously-``RENDERED``/``CACHED`` chunks are reused as ``CACHED`` -- but
  only when their ``video_file`` still exists on disk *and* the
  :class:`~music_video_maker.contracts.ChunkFingerprint` it was rendered for
  still matches the one the caller is asking for (issue #34) -- including
  the ``noise_seed`` it was rendered under (issue #38), so a run is
  reproducible and a re-seed is a visible reason to re-render rather than a
  silent one. A state file pointing at a deleted video, or at a chunk
  rendered for a span the timeline no longer has, re-renders instead of
  silently producing a run with a missing chunk or a desynced one.
  Previously ``DEAD_LETTERED`` chunks are always retried on resume.
* **Run state schema version.** ``run_state.json`` carries
  :data:`RUN_STATE_SCHEMA_VERSION`. A file written by any other version is
  rejected outright rather than misread -- a v1 file records no fingerprints
  at all, so nothing in it can be proven to belong to the current timeline.
* **Pre-flight disk check.** Before any rendering starts, free space at
  ``output_dir`` is checked against ``min_free_disk_gb`` through an
  injectable ``disk_usage`` seam (default ``shutil.disk_usage``). This is a
  local-disk check only -- there is no ComfyUI endpoint that reports
  server-side free disk, so server-side disk-full is instead caught
  reactively via the ENOSPC-signature classification above.
* **Between-chunk VRAM re-check (issue #23).** ``custody.py``'s pre-flight
  free-VRAM assertion runs once, before the run starts, and cannot see
  another process claiming the card afterwards -- which is exactly how the
  2026-08-07 outage happened: H3 staged its ~20GB onto a contended card and
  went **silent** rather than raising CUDA OOM, wedging the host badly
  enough to need a power cycle. If a ``vram_probe`` seam is injected (a
  zero-arg callable returning free VRAM in GB or ``None`` -- see
  ``custody.build_vram_probe``), this module re-reads it immediately before
  submitting *each* chunk that actually needs to render (cached/resumed
  chunks never touch the GPU, so they're skipped). A reading below
  ``min_free_vram_gb`` persists the run state accumulated so far and raises
  :class:`VramBelowFloorError` -- loudly, and without returning a run state
  that looks complete -- rather than risking a wedge; ``--resume`` then
  picks up from the last chunk that actually rendered. An unreadable
  reading (ComfyUI unreachable, unparseable) is logged and the run
  continues, mirroring ``NullCustodyManager``'s degrade-gracefully
  behaviour -- a best-effort check must not fail a run over its own
  flakiness. Every reading is logged at INFO regardless of outcome: on the
  incident night the only VRAM evidence came from ``nvidia-smi`` run by hand
  afterwards, and the run's own logs said nothing about the card.
  ``vram_probe=None`` (the default) skips the check entirely, preserving
  prior behaviour for any caller that doesn't wire it up.

Index-space guard: chunk ids, :class:`~music_video_maker.contracts.AlignedSegment`
indices and :class:`~music_video_maker.contracts.LyricLine` indices are all
bare ``int`` and are *not* interchangeable (this has bitten the project
twice already). Wherever this module accepts two chunk-carrying values
together -- an ``ExecutionClient.execute()`` result against the chunk id it
was asked to render, or a ``RunState.results`` dict key against the
``ChunkResult.chunk_id`` stored under it -- it asserts they agree and raises
:class:`ChunkIdMismatchError` naming both values.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
import uuid
from collections.abc import Callable, Collection, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import asdict, dataclass, replace
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from music_video_maker.continuity import chain_reuse_blocked
from music_video_maker.contracts import (
    ChunkFingerprint,
    ChunkResult,
    ChunkStatus,
    ExecutionClient,
    RunState,
    TimingUnverified,
    VramStopEvent,
    Workflow,
)
from music_video_maker.custody import DEFAULT_MIN_FREE_VRAM_GB
from music_video_maker.execution import (
    JobTokenInUseError,
    PromptSubmissionError,
    SubmissionUnresolvedError,
    WebSocketTimeoutError,
)

if TYPE_CHECKING:
    from music_video_maker.config import RunConfig

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Injectable seams
# --------------------------------------------------------------------------- #

WorkflowProvider = Callable[[int, RunState], Workflow]
"""Given a chunk id and the ``RunState`` accumulated so far, returns the
workflow to submit for that chunk. Called immediately before *each* attempt
(never cached up front), so a chunk whose predecessor dead-lettered gets a
freshly-decided workflow. A provider that raises counts as that attempt
failing and is fed into the normal retry/dead-letter path."""

Sleeper = Callable[[float], None]
"""A ``time.sleep``-shaped backoff seam. Real ``time.sleep`` must never run
in a test -- inject a recording stub instead."""

DiskUsage = Callable[[str], Any]
"""A ``shutil.disk_usage``-shaped seam: takes a path, returns an object with
a ``.free`` attribute (bytes)."""

VramProbe = Callable[[], "float | None"]
VramReleaser = Callable[[], None]
"""Zero-arg seam that asks ComfyUI to unload its models (``POST /free``) --
``custody.build_vram_releaser``. Returning is NOT evidence the memory is back:
measured 2026-09-20, a reading taken one second after it returned still showed
the old weights. Only a probe reading is."""

DEFAULT_RELEASE_WAIT_SECONDS = 120.0
DEFAULT_RELEASE_POLL_SECONDS = 2.0
"""A zero-arg seam: call it, get a fresh free-VRAM-in-GB reading, or ``None``
when the reading can't be trusted (issue #23). Deliberately a plain callable
rather than a ``(session, base_url)`` pair -- this module owns *what to do*
with a reading, not *how* it's taken. ``custody.build_vram_probe(session,
base_url)`` builds one of these bound to a real ComfyUI session; tests inject
a scripted stub instead. ``None`` here (the default) disables the check
entirely, preserving prior behaviour for a caller that doesn't wire it up."""


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class ResilienceError(RuntimeError):
    """Base class for every error raised by this module."""


class DiskPreflightError(ResilienceError):
    """Raised when free disk space is below ``min_free_disk_gb`` before a
    run starts. The whole point is to refuse loudly up front rather than
    hitting ENOSPC forty chunks in."""


class VramBelowFloorError(ResilienceError):
    """Raised when a between-chunk free-VRAM reading (issue #23) drops below
    ``min_free_vram_gb`` partway through a run.

    Unlike a transient chunk failure, this is deliberately **not** retried
    and **not** swallowed into a dead-lettered chunk: the failure mode it
    guards against is H3 staging its ~20GB onto a contended card and going
    silent rather than raising CUDA OOM, wedging the host badly enough to
    need a power cycle. The run state accumulated so far is persisted before
    this is raised, so ``--resume`` picks up from the last chunk that
    actually rendered -- converting "wedged host, power cycle, 90-minute
    outage" into "run stopped after chunk N, resume when the card is free".
    """


class RunStateSchemaError(ResilienceError):
    """Raised when ``run_state.json`` carries a ``schema_version`` this build
    does not write (issue #34).

    Refusing is the whole point: a v1 file records no per-chunk fingerprints,
    so every chunk in it is un-provable, and reading it as if it were current
    would reuse chunks that may belong to a timeline that no longer exists.
    """


class ChunkIdMismatchError(ResilienceError):
    """Index-space guard: two chunk-carrying values disagreed on chunk id.

    Raised, never silently coerced, whenever this module can cross-check a
    chunk id against another chunk id it should equal (an
    ``ExecutionClient.execute()`` result against the id it was asked to
    render, or a ``RunState.results`` dict key against the ``ChunkResult``
    stored under it).
    """

    def __init__(self, expected: int, actual: int, *, context: str = "") -> None:
        self.expected = expected
        self.actual = actual
        suffix = f" ({context})" if context else ""
        super().__init__(
            f"chunk id mismatch{suffix}: expected chunk_id={expected}, got chunk_id={actual}"
        )


def _assert_chunk_id(expected: int, actual: int, *, context: str) -> None:
    if expected != actual:
        logger.error(
            "Index-space guard failed (%s): expected chunk_id=%s, got chunk_id=%s",
            context,
            expected,
            actual,
        )
        raise ChunkIdMismatchError(expected, actual, context=context)


# --------------------------------------------------------------------------- #
# Failure classification
# --------------------------------------------------------------------------- #


class _FailureClass(str, Enum):
    RETRYABLE = "retryable"
    DISK_FULL = "disk_full"
    FATAL = "fatal"


_DISK_FULL_SIGNATURES = (
    "no space left on device",
    "enospc",
    "disk full",
    "errno 28",
)


def _looks_like_disk_full(exc: BaseException) -> bool:
    """Best-effort ENOSPC sniff across an exception and its cause chain.

    Catches the real path: ``execution.py``'s ``_write_video`` wraps an
    ``OSError`` (whose ``str()`` includes the OS's "No space left on
    device" text) in an ``OutputRetrievalError``. A generic non-200 from
    ``/view`` (e.g. an arbitrary server 500) does *not* match and stays
    generically retryable -- only an actual ENOSPC-shaped message dead-letters
    immediately.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        text = str(current).lower()
        if any(sig in text for sig in _DISK_FULL_SIGNATURES):
            return True
        current = current.__cause__ or current.__context__
    return False


def _classify_failure(exc: BaseException) -> _FailureClass:
    """Whether a failed attempt is worth another.

    Nothing in this package passes a job token through the resilient runner
    today. Before anything does, ``--resume`` must be taught not to send a
    dead-lettered chunk whose submission is unresolved.
    """
    if isinstance(exc, (SubmissionUnresolvedError, JobTokenInUseError)):
        # A job may be queued or running under the token: no retry, and no
        # /interrupt, which would stop it.
        return _FailureClass.FATAL
    if _looks_like_disk_full(exc):
        return _FailureClass.DISK_FULL
    if isinstance(exc, PromptSubmissionError) and exc.node_errors:
        return _FailureClass.FATAL
    # Everything else -- WS timeout/disconnect, CUDA OOM, missing history,
    # bad /view output, a bare PromptSubmissionError with no node_errors
    # (e.g. a network hiccup on /prompt), or an unexpected exception raised
    # by a WorkflowProvider -- is treated as transient and retried; it will
    # still dead-letter once max_render_attempts is exhausted.
    return _FailureClass.RETRYABLE


# --------------------------------------------------------------------------- #
# Per-chunk resume reason (issue #36)
# --------------------------------------------------------------------------- #

# The ``ChunkResult.rerender_reason`` vocabulary. Plain string constants,
# not an ``Enum``, deliberately -- ``ChunkResult.rerender_reason`` is a bare
# ``str | None`` in ``contracts.py``, which must not import this module (see
# contracts.py's own "append-mostly, dependency-free" rule), so there is
# nowhere shared to put an enum both sides could import without a cycle.
_REASON_EXPLICIT_SELECTION = "explicit_selection"
_REASON_VIDEO_MISSING = "video_missing"
_REASON_NO_FINGERPRINT = "no_fingerprint"
_REASON_CHAIN_BLOCKED = "chain_blocked"
_REASON_CONDITIONING_CHANGED = "conditioning_changed"
_REASON_TIMELINE_CHANGED = "timeline_changed"
_REASON_CONTENT_CHANGED = "content_changed"
_REASON_STACK_CHANGED = "stack_changed"
"""Issue #95, and the only reason here an operator has to ask for: a cached
chunk rendered by a different ComfyUI/torch build than this run's. Never set
unless ``resume_require_same_stack`` is on -- the default is to reuse the
chunk and report the split once, at the end of the run."""


@dataclass(frozen=True)
class _RerenderReason:
    """Internal pairing of a :data:`_REASON_*` category with the
    ``ChunkFingerprint`` field names behind it (empty for the three reasons
    that are not a field comparison). ``_reusable_cached_result`` returns one
    of these instead of ``None`` for every path that rejects a cached chunk;
    ``render_run`` unpacks it onto the freshly rendered ``ChunkResult`` as
    ``rerender_reason`` / ``rerender_reason_fields``. Not itself part of the
    public contract -- ``ChunkResult`` stores the two fields it carries as
    plain ``str`` / ``tuple[str, ...]``, per the module note above."""

    category: str
    fields: tuple[str, ...] = ()


def _as_cached(existing: ChunkResult) -> ChunkResult:
    """The prior run's ``ChunkResult``, re-stamped as this run's ``CACHED``
    one -- the single place ``--resume`` turns a reused chunk into a result.

    Two fields on ``existing`` describe the run that *made* the file and not
    this one, and they are treated differently on purpose:

    * ``render_seconds`` is **kept**. It remains true of the mp4 that exists
      (some earlier render really did take that long to produce it), and
      every consumer already knows it is foreign data: ``progress.py``'s
      finish projection excludes cached chunks by status for exactly this
      reason (its D3, and CLAUDE.md's bullet on it). Zeroing it would throw
      away a real measurement to avoid a misreading that is already guarded.
    * ``rerender_reason`` / ``rerender_reason_fields`` are **cleared**. They
      answer "why did *this* run re-render this chunk instead of reusing
      it", and this run did not re-render it -- it is reusing it right here.
      Carried forward from a previous ``--resume``, a reused chunk claims a
      rejection that did not happen this run, and a monitor (issue #36) shows
      "cached ... content_changed (prompt_hash)" beside a chunk nothing
      compared or rejected. ``ChunkResult.rerender_reason``'s own docstring
      already says ``None`` is what a reused chunk carries; before this
      helper existed, the code did not agree with it.

    Found on the 2026-09-20 real-render acceptance of issue #36 (the run that
    edited one shot line, re-rendered chunk 42 as ``content_changed`` and
    reused 41 and 43): the same carry-forward shape as ``render_seconds``,
    one field over."""
    return replace(
        existing,
        status=ChunkStatus.CACHED,
        rerender_reason=None,
        rerender_reason_fields=(),
    )


# --------------------------------------------------------------------------- #
# RunState (de)serialization -- atomic persistence for --resume
# --------------------------------------------------------------------------- #


RUN_STATE_SCHEMA_VERSION = 2
"""Version stamped into ``run_state.json``.

* 1 -- no ``schema_version`` key and no per-chunk fingerprints (pre-#34).
* 2 -- ``schema_version`` plus a ``fingerprint`` on every result.

Bump this whenever a resumed run could *misread* an older file. A v1 file is
not upgradable: the information a v2 reader needs to prove a cached chunk
belongs to the current timeline was never written down.

Issue #38 added ``fingerprint.noise_seed`` **without** a bump, deliberately.
An early-v2 file simply has no ``noise_seed`` key, which deserializes to
``None`` -- *unrecorded*, which :class:`ChunkFingerprint` already treats as
"cannot prove a match" rather than as agreement. So such a chunk re-renders
against a run that names a seed, for the precise reason logged, and stays
reusable for one that does not; nothing is misread either way. Bumping instead
would have thrown away a whole file's worth of still-valid timeline evidence,
unescapably, to re-derive a conclusion the field comparison already reaches --
and ``resume_ignore_prompt_changes`` would have had nothing to forgive.

Issue #95 added ``fingerprint.comfyui_version`` / ``fingerprint.torch_version``
without a bump for a *stronger* reason than #38's. The rule for bumping is "a
field whose absence could be misread as agreement", and these two cannot be
misread in either direction: ``ChunkFingerprint.stack_differences`` skips a
field either side leaves ``None``, so a pre-#95 file neither claims to match
this run's stack nor claims to differ from it -- it is counted and reported as
unknown. A bump would make every in-flight render un-resumable in order to
record which build produced chunks that are, in every other respect, provably
the right ones."""


def _serialize_fingerprint(fingerprint: ChunkFingerprint) -> dict[str, Any]:
    return {
        "start": fingerprint.start,
        "end": fingerprint.end,
        "timeline": fingerprint.timeline,
        "frame_count": fingerprint.frame_count,
        "render_frames": fingerprint.render_frames,
        "render_width": fingerprint.render_width,
        "render_height": fingerprint.render_height,
        "prompt_hash": fingerprint.prompt_hash,
        "character": fingerprint.character,
        "image_ref": fingerprint.image_ref,
        "present_cast": (
            list(fingerprint.present_cast) if fingerprint.present_cast is not None else None
        ),
        "noise_seed": fingerprint.noise_seed,
        "chained_from": fingerprint.chained_from,
        "conditioning_source": fingerprint.conditioning_source,
        "instrumental_audio_gain_db": fingerprint.instrumental_audio_gain_db,
        "text_encoder": fingerprint.text_encoder,
        "lora": fingerprint.lora,
        "lora_strength": fingerprint.lora_strength,
        "template_hash": fingerprint.template_hash,
        "comfyui_version": fingerprint.comfyui_version,
        "torch_version": fingerprint.torch_version,
    }


def _deserialize_fingerprint(raw: dict[str, Any] | None) -> ChunkFingerprint | None:
    if not raw:
        return None
    return ChunkFingerprint(
        start=float(raw["start"]),
        end=float(raw["end"]),
        # Absent in a file written before issue #66: None = the song, which is
        # also what a song chunk records today -- so an old file and a
        # segment-free run compare equal and neither re-renders. That exact
        # coincidence is why this field needed no schema_version bump; see
        # RUN_STATE_SCHEMA_VERSION for the general rule.
        timeline=raw.get("timeline"),
        frame_count=raw.get("frame_count"),
        # Absent in a file written before issue #100, and absent in every file
        # a run without ``boundary_overrun`` writes -- both mean "rendered
        # exactly to length", which is the same thing, so an old file and a
        # default run compare equal and neither re-renders. The same
        # coincidence as ``timeline`` above, and the same reason this needed no
        # schema_version bump.
        render_frames=raw.get("render_frames"),
        render_width=raw.get("render_width"),
        render_height=raw.get("render_height"),
        prompt_hash=raw.get("prompt_hash"),
        character=raw.get("character"),
        image_ref=raw.get("image_ref"),
        # Absent in a file written before issue #59: None = unrecorded, which
        # is also how a run that staged nobody records it, so an old file and
        # a present-cast-free run compare equal and neither re-renders.
        present_cast=(
            tuple(raw["present_cast"]) if raw.get("present_cast") is not None else None
        ),
        # Absent in a file written before issue #38: ``None`` means the seed
        # was never recorded, which is not evidence that it was 0. See
        # RUN_STATE_SCHEMA_VERSION for why that is handled here rather than by
        # a version bump.
        noise_seed=raw.get("noise_seed"),
        # Absent in a file written before issue #28: None = unchained, which
        # is also the safe reading -- an unchained chunk depends on nobody's
        # pixels, so the chain-reuse rule simply never blocks it.
        chained_from=raw.get("chained_from"),
        # Absent in a file written before issue #25: None = unrecorded, which
        # proves nothing and never compares equal to a named source.
        conditioning_source=raw.get("conditioning_source"),
        # Absent in a file written before F26: None = unattenuated, which is
        # what every pre-F26 run actually did, so this one key is a true
        # default rather than "unrecorded".
        instrumental_audio_gain_db=raw.get("instrumental_audio_gain_db"),
        # Absent in a file written before issue #39: None = unrecorded, which
        # is not evidence that the chunk was encoded by the encoder this run
        # names. Same no-bump reasoning as noise_seed above -- an early-v2
        # reader cannot *misread* a missing key, it just cannot prove a match.
        text_encoder=raw.get("text_encoder"),
        # Absent before issue #62: None = no adapter, which is the same pixels
        # as unrecorded, so an old file and a LoRA-free run compare equal.
        lora=raw.get("lora"),
        lora_strength=raw.get("lora_strength"),
        # Absent in a file written before issue #45: None = unrecorded, which
        # is not evidence that the chunk rendered through the template this run
        # loaded. That reading is the whole point -- a state file from before
        # the graph was hashed cannot prove its chunks predate a template edit,
        # so it must not claim to.
        template_hash=raw.get("template_hash"),
        # Absent in a file written before issue #95: None = unrecorded, and
        # unrecorded is *unknown* rather than "a different stack". These two
        # are the only fingerprint fields where None is neither a value nor a
        # reason to re-render -- ChunkFingerprint.stack_differences skips a
        # field either side leaves None, so an old file reports as "stack
        # unknown for N chunk(s)" and reuses exactly as it always did.
        comfyui_version=raw.get("comfyui_version"),
        torch_version=raw.get("torch_version"),
    )


def _serialize_result(result: ChunkResult) -> dict[str, Any]:
    return {
        "chunk_id": result.chunk_id,
        "status": result.status.value,
        "video_file": str(result.video_file) if result.video_file is not None else None,
        "prompt_id": result.prompt_id,
        "attempts": result.attempts,
        "errors": list(result.errors),
        "render_seconds": result.render_seconds,
        "fingerprint": (
            _serialize_fingerprint(result.fingerprint) if result.fingerprint is not None else None
        ),
        # Issue #36. Written unconditionally, `null` when unset, matching
        # every other optional field above (`prompt_id`, `render_seconds`,
        # `fingerprint`) rather than omitting the key -- a reader that does
        # `raw.get(...)` cannot tell "absent because unset" from "absent
        # because an older build never wrote this key" either way, so there
        # is no information lost by always writing it, and the schema stays
        # one shape instead of two.
        "free_vram_gb_before": result.free_vram_gb_before,
        "rerender_reason": result.rerender_reason,
        "rerender_reason_fields": list(result.rerender_reason_fields),
    }


def _deserialize_result(raw: dict[str, Any]) -> ChunkResult:
    video_file = raw.get("video_file")
    return ChunkResult(
        chunk_id=int(raw["chunk_id"]),
        status=ChunkStatus(raw["status"]),
        video_file=Path(video_file) if video_file else None,
        prompt_id=raw.get("prompt_id"),
        attempts=int(raw.get("attempts", 1)),
        errors=tuple(raw.get("errors") or ()),
        render_seconds=raw.get("render_seconds"),
        fingerprint=_deserialize_fingerprint(raw.get("fingerprint")),
        # Absent in a file written before issue #36: `.get(...)` -> `None` /
        # `()`, which is exactly "unrecorded" for a field that did not exist
        # yet -- no schema_version bump needed, same reasoning as
        # `noise_seed` above. Neither field ever participates in a `--resume`
        # comparison (see `ChunkResult.free_vram_gb_before` /
        # `.rerender_reason`), so there is nothing here that could be
        # *misread*, only something that is simply not there yet to read.
        free_vram_gb_before=raw.get("free_vram_gb_before"),
        rerender_reason=raw.get("rerender_reason"),
        rerender_reason_fields=tuple(raw.get("rerender_reason_fields") or ()),
    )


def _serialize_vram_stop(event: VramStopEvent | None) -> dict[str, Any] | None:
    if event is None:
        return None
    return {
        "chunk_id": event.chunk_id,
        "free_vram_gb": event.free_vram_gb,
        "floor_gb": event.floor_gb,
    }


def _deserialize_vram_stop(raw: dict[str, Any] | None) -> VramStopEvent | None:
    if not raw:
        return None
    return VramStopEvent(
        chunk_id=int(raw["chunk_id"]),
        free_vram_gb=float(raw["free_vram_gb"]),
        floor_gb=float(raw["floor_gb"]),
    )


def _serialize_run_state(run_state: RunState) -> dict[str, Any]:
    return {
        "schema_version": RUN_STATE_SCHEMA_VERSION,
        "run_id": run_state.run_id,
        "results": {
            str(chunk_id): _serialize_result(result)
            for chunk_id, result in run_state.results.items()
        },
        # Issue #23/#36. Absent (None -> null) on every run that never hit
        # the floor -- which is every run before this field existed and most
        # runs after it -- so an old reader that has never heard of this key
        # simply never sees it change shape.
        "vram_stop": _serialize_vram_stop(run_state.vram_stop),
        # Issue #104 (a). Informational and additive: absent in an older file
        # (read as empty), never part of the --resume match, so no schema bump.
        "timing_unverified": {
            str(chunk_id): asdict(entry)
            for chunk_id, entry in sorted(run_state.timing_unverified.items())
        },
    }


def _deserialize_run_state(payload: dict[str, Any]) -> RunState:
    version = payload.get("schema_version")
    if version != RUN_STATE_SCHEMA_VERSION:
        raise RunStateSchemaError(
            f"run state schema_version={version!r}, this build reads and writes "
            f"{RUN_STATE_SCHEMA_VERSION}"
            + (
                " -- a file with no schema_version predates per-chunk fingerprints "
                "(issue #34), so nothing in it can be proven to belong to the current "
                "chunk timeline"
                if version is None
                else ""
            )
        )

    results: dict[int, ChunkResult] = {}
    for key, raw in (payload.get("results") or {}).items():
        result = _deserialize_result(raw)
        chunk_id = int(key)
        _assert_chunk_id(
            chunk_id, result.chunk_id, context="run state file key vs ChunkResult.chunk_id"
        )
        results[chunk_id] = result
    return RunState(
        run_id=payload["run_id"],
        results=results,
        # Absent in a file written before issue #36: `.get(...)` -> `None`,
        # the correct reading for "this run never hit the floor" and for
        # "this build predates the field" alike -- see `_deserialize_result`.
        vram_stop=_deserialize_vram_stop(payload.get("vram_stop")),
        timing_unverified={
            int(key): TimingUnverified(**raw)
            for key, raw in (payload.get("timing_unverified") or {}).items()
        },
    )


def load_run_state(path: Path | str) -> RunState:
    """Read and deserialize a ``run_state.json`` from ``path``.

    The public counterpart of ``ResilientRunner._read_run_state``, and the
    fix for the reach ``progress.read_run_state`` used to make into this
    module's private ``_deserialize_run_state`` (issue #36's "Gaps" section
    named this directly: a public loader was "proposed to that file's owner
    rather than taken", and this is that proposal taken). Raises
    :class:`RunStateSchemaError` (via ``_deserialize_run_state``) on a
    ``schema_version`` this build does not read, :class:`ChunkIdMismatchError`
    on the index-space guard, ``OSError`` if ``path`` cannot be read, and
    ``json.JSONDecodeError`` on a torn or malformed file -- deliberately not
    collapsed into one exception type here, because the two sanctioned
    callers want different things: ``ResilientRunner`` (via
    ``_read_run_state``) lets ``RunStateSchemaError`` and
    ``ChunkIdMismatchError`` fall through to its own fresh-run fallback,
    while ``progress.read_run_state`` collapses all of the above into
    :class:`~music_video_maker.progress.ProgressError` for a poller that only
    ever wants "not ready yet, try again"."""
    resolved = Path(path)
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    return _deserialize_run_state(payload)


def dump_run_state(run_state: RunState) -> dict[str, Any]:
    """The JSON-able dict :func:`load_run_state` (and ``run_state.json``
    itself) shapes ``RunState`` into -- the public counterpart of
    ``_serialize_run_state``, for a caller that wants the schema (to build a
    fixture, or write the file some way other than
    ``ResilientRunner._persist``'s atomic temp-file-plus-``os.replace``)
    without reaching into a private function."""
    return _serialize_run_state(run_state)


def _first_existing_ancestor(path: Path) -> Path:
    for candidate in (path, *path.parents):
        if candidate.exists():
            return candidate
    return Path(path.anchor) if path.anchor else Path(".")


def preflight_disk_check(
    output_dir: Path | str,
    *,
    min_free_disk_gb: float,
    disk_usage: DiskUsage = shutil.disk_usage,
) -> float:
    """The issue #10 pre-flight, as a function: free space at the first
    existing ancestor of ``output_dir``, refused below ``min_free_disk_gb``.

    Returns the reading in GB; raises :class:`DiskPreflightError` when the
    directory cannot be stat'ed or the space is short.
    :meth:`ResilientRunner._preflight_disk_check` is now a call to this, and
    so is the web monitor's control gate
    (:mod:`music_video_maker.control`) -- one copy of the check, so a start
    from a browser cannot be gated more loosely than a start from the CLI."""
    check_path = _first_existing_ancestor(Path(output_dir))
    try:
        usage = disk_usage(str(check_path))
    except OSError as exc:
        logger.exception("Pre-flight disk check could not stat %s", check_path)
        raise DiskPreflightError(
            f"could not determine free disk space at {check_path}: {exc}"
        ) from exc

    free_gb = usage.free / (1024**3)
    if free_gb < min_free_disk_gb:
        logger.error(
            "Pre-flight disk check FAILED: only %.2f GB free at %s, need >= %.2f GB -- "
            "refusing to start the run",
            free_gb,
            check_path,
            min_free_disk_gb,
        )
        raise DiskPreflightError(
            f"only {free_gb:.2f} GB free at {check_path} "
            f"(need >= {min_free_disk_gb:.2f} GB)"
        )
    logger.info(
        "Pre-flight disk check OK: %.2f GB free at %s (>= %.2f GB required)",
        free_gb,
        check_path,
        min_free_disk_gb,
    )
    return free_gb


# --------------------------------------------------------------------------- #
# The state machine
# --------------------------------------------------------------------------- #


class ResilientRunner:
    """Fault-tolerant wrapper around a ``contracts.ExecutionClient``."""

    def __init__(
        self,
        execution_client: ExecutionClient,
        *,
        run_state_file: Path,
        watchdog_timeout_seconds: float = 900.0,
        max_render_attempts: int = 3,
        retry_backoff_seconds: float = 5.0,
        min_free_disk_gb: float = 20.0,
        run_id: str | None = None,
        sleeper: Sleeper = time.sleep,
        disk_usage: DiskUsage = shutil.disk_usage,
        ignore_prompt_changes: bool = False,
        require_same_stack: bool = False,
        vram_probe: VramProbe | None = None,
        min_free_vram_gb: float = DEFAULT_MIN_FREE_VRAM_GB,
        between_chunk_min_free_vram_gb: float | None = None,
        vram_releaser: VramReleaser | None = None,
        release_wait_seconds: float = DEFAULT_RELEASE_WAIT_SECONDS,
        release_poll_seconds: float = DEFAULT_RELEASE_POLL_SECONDS,
    ) -> None:
        self.execution_client = execution_client
        self.run_state_file = Path(run_state_file)
        self.watchdog_timeout_seconds = watchdog_timeout_seconds
        self.max_render_attempts = max_render_attempts
        self.retry_backoff_seconds = retry_backoff_seconds
        self.min_free_disk_gb = min_free_disk_gb
        self.run_id = run_id
        self.sleeper = sleeper
        self.disk_usage = disk_usage
        self.ignore_prompt_changes = ignore_prompt_changes
        """Issue #34: reuse a cached chunk whose span is unchanged but whose
        *prompt* changed. Covers the content tier only -- a moved span or a
        changed resolution is never reusable, by flag or otherwise."""
        self.require_same_stack = require_same_stack
        """Issue #95: re-render any cached chunk whose recorded ComfyUI/torch
        build differs from this run's. **Off by default**, which is the whole
        design -- the stack tier reports and the operator decides, because the
        only remedy is re-rendering the video and the run does not get to
        spend those hours on the operator's behalf.

        Deliberately *not* a ``ChunkFingerprint`` field, unlike the stack
        versions it acts on. It is a resume policy, like
        :attr:`ignore_prompt_changes`: it changes which cached chunks are
        reused, never what a rendered chunk is. Fingerprinting a policy would
        make every chunk rendered under it compare unequal to the same pixels
        rendered without it.

        Not escapable via ``ignore_prompt_changes`` either, and not because it
        outranks it -- the two answer different questions. That flag forgives
        an edit to *this run's* config; a stack difference is not something
        this run's config said."""
        self.vram_probe = vram_probe
        """Issue #23: zero-arg seam re-read immediately before submitting
        each chunk that actually needs to render. ``None`` (the default)
        disables the between-chunk check entirely -- see the module
        docstring's "Between-chunk VRAM re-check" section."""
        self.min_free_vram_gb = min_free_vram_gb
        """The custody pre-flight's COLD-CARD floor, kept here only for
        reporting. Deliberately *not* the between-chunk threshold -- see
        :attr:`between_chunk_min_free_vram_gb`."""
        self.between_chunk_min_free_vram_gb = between_chunk_min_free_vram_gb
        """Optional floor for the between-chunk reading. ``None`` (the
        default) means report, never gate.

        This is a separate knob from ``min_free_vram_gb`` because the two
        measure different worlds. Before the run the card is cold and ~20 GB
        is free; once ComfyUI stages H3 it holds ~19995 MB and *never unloads
        between prompts*, so a healthy mid-render reading on the 4090 is
        1.5-5 GB. Gating that against the cold-card floor aborted a real run
        after its first chunk (measured 2026-08-08: 20.72 GB before chunk 0,
        1.54 GB before chunk 1). Only set this to a number you have watched
        your own card hold steadily mid-render -- and note our own workload
        swings several GB between sampler and VAE decode, so a tight
        threshold will fire on us rather than on an intruder."""
        self.vram_releaser = vram_releaser
        """``release_vram_between_chunks`` (2026-09-21). When set, every chunk
        after one that staged weights is preceded by a release and a wait for
        the card to read back at least :attr:`min_free_vram_gb` -- the cold-card
        floor, which means something again once our own weights are gone. On
        ComfyUI 0.35.1 / torch 2.14 H3 resident between chunks leaves under
        1 GB with no other tenant at all (0.82 GB measured 2026-09-20), so the
        resident-card floor above cannot tell us from an intruder; after a
        release, the cold floor can. Costs one re-stage of H3 per chunk."""
        self.release_wait_seconds = release_wait_seconds
        self.release_poll_seconds = release_poll_seconds
        self._staged_since_release = False

        if hasattr(execution_client, "ws_timeout"):
            logger.info(
                "Configuring execution client watchdog: ws_timeout=%.1fs",
                watchdog_timeout_seconds,
            )
            execution_client.ws_timeout = watchdog_timeout_seconds  # type: ignore[attr-defined]
        else:
            logger.debug(
                "execution_client has no ws_timeout attribute -- watchdog timeout was not "
                "configured on it (fine for a test double that doesn't need it)"
            )

    @classmethod
    def from_config(
        cls,
        config: RunConfig,
        execution_client: ExecutionClient,
        *,
        run_id: str | None = None,
        sleeper: Sleeper = time.sleep,
        disk_usage: DiskUsage = shutil.disk_usage,
        vram_probe: VramProbe | None = None,
        vram_releaser: VramReleaser | None = None,
    ) -> ResilientRunner:
        """Convenience constructor reading the Wave 3 knobs off a loaded
        ``RunConfig`` (issue #2/#10). ``load_config`` always resolves
        ``run_state_file``, so this raises loudly if handed a
        hand-constructed config that left it ``None``.

        ``vram_probe`` (issue #23) is a caller-supplied seam, not something
        this method can build itself: constructing one needs an HTTP session
        bound to ``config.comfyui_url`` (``custody.build_vram_probe``), and
        that session lives with whatever already built the execution client
        -- this module stays free of ``requests``. Omitting it (the default)
        disables the between-chunk VRAM re-check.
        """
        if config.run_state_file is None:
            raise ResilienceError(
                "config.run_state_file is None -- load_config() always resolves it; "
                "pass a fully-loaded RunConfig, not a hand-constructed one"
            )
        return cls(
            execution_client,
            run_state_file=config.run_state_file,
            watchdog_timeout_seconds=config.watchdog_timeout_seconds,
            max_render_attempts=config.max_render_attempts,
            retry_backoff_seconds=config.retry_backoff_seconds,
            min_free_disk_gb=config.min_free_disk_gb,
            run_id=run_id,
            sleeper=sleeper,
            disk_usage=disk_usage,
            ignore_prompt_changes=config.resume_ignore_prompt_changes,
            require_same_stack=config.resume_require_same_stack,
            vram_probe=vram_probe,
            min_free_vram_gb=config.min_free_vram_gb,
            between_chunk_min_free_vram_gb=config.between_chunk_min_free_vram_gb,
            vram_releaser=vram_releaser,
        )

    # -- public entry point -------------------------------------------------- #

    def render_run(
        self,
        chunk_ids: Sequence[int],
        provider: WorkflowProvider,
        output_dir: Path,
        *,
        resume: bool = False,
        fingerprints: Mapping[int, ChunkFingerprint] | None = None,
        fingerprint_amender: Callable[[int, ChunkFingerprint], ChunkFingerprint] | None = None,
        force_chunk_ids: Collection[int] | None = None,
        timing_unverified: Mapping[int, TimingUnverified] | None = None,
    ) -> RunState:
        """Render every chunk in ``chunk_ids``, reusing prior work on ``resume``.

        ``timing_unverified`` (issue #104 (a)) is the chunks this invocation's
        alignment could not verify. It is recorded in the run state and changes
        nothing else: no chunk is skipped, reordered or re-rendered because of
        it. ``None`` (the caller computed nothing) leaves an empty record;
        ``{}`` says "checked, none".

        ``fingerprints`` (issue #34) maps chunk id -> what that chunk is being
        rendered *for* this run: its span, frame count, resolution and prompt.
        It is recorded alongside each result and, on a resumed run, compared
        against what the cached chunk was actually rendered for -- a chunk
        whose span moved is re-rendered rather than reused into a silently
        desynced video. Omitting it keeps the old existence-only behaviour and
        says so in the log; it is never silently assumed to match.

        ``fingerprint_amender`` (issue #28) is called after a chunk actually
        renders, with the chunk id and the planned fingerprint, and its return
        value is what gets recorded. The chaining decision is only knowable
        after the provider runs -- a degraded chunk falls back to unchained --
        and recording the plan instead of the truth would make ``--resume``
        compare against a fingerprint the render never had. It is never called
        for reused chunks: their recorded fingerprint IS the truth.
        """
        output_dir = Path(output_dir)
        self._preflight_disk_check(output_dir)

        run_state = self._load_or_init_run_state(resume=resume)
        # Describes THIS invocation's alignment, so it replaces whatever a resumed
        # file carried (a re-alignment may clear a chunk, or flag a new one).
        run_state.timing_unverified = dict(timing_unverified or {})
        if run_state.timing_unverified:
            self._persist(run_state)
        wholesale_change = (
            self._report_timeline_change(run_state, chunk_ids, fingerprints) if resume else False
        )

        self._force_chunk_ids = frozenset(force_chunk_ids or ())
        # The custody pre-flight has just read the card cold; nothing to free
        # until this run stages something.
        self._staged_since_release = False

        # Issue #28: chunk ids that re-rendered THIS run. A cached chunk whose
        # first frame came from one of these was seeded from footage that no
        # longer exists; chunks render in ascending id order and the chain
        # reaches back one chunk, so checking as we go propagates the rule
        # down the whole chain by itself.
        rerendered: set[int] = set()

        for chunk_id in chunk_ids:
            expected = fingerprints.get(chunk_id) if fingerprints is not None else None
            cached, rerender_reason = (
                self._reusable_cached_result(
                    run_state,
                    chunk_id,
                    expected,
                    quiet=wholesale_change,
                    rerendered=rerendered,
                )
                if resume
                else (None, None)
            )
            if cached is not None:
                _store_result(run_state, chunk_id, cached)
                logger.info(
                    "Chunk %d reused from a previous run (resume): %s", chunk_id, cached.video_file
                )
            else:
                # Issue #23: one probe reading per chunk, taken before the
                # first attempt -- see ChunkResult.free_vram_gb_before's
                # docstring for why retries inside _render_chunk do not
                # re-probe.
                if self.vram_releaser is not None and self._staged_since_release:
                    free_vram_gb_before = self._release_and_wait(chunk_id, run_state)
                else:
                    free_vram_gb_before = self._check_vram_before_chunk(chunk_id, run_state)
                result = self._render_chunk(chunk_id, provider, run_state, output_dir)
                self._staged_since_release = True
                result = replace(result, free_vram_gb_before=free_vram_gb_before)
                if expected is not None:
                    recorded = (
                        fingerprint_amender(chunk_id, expected)
                        if fingerprint_amender is not None
                        else expected
                    )
                    result = replace(result, fingerprint=recorded)
                if rerender_reason is not None:
                    result = replace(
                        result,
                        rerender_reason=rerender_reason.category,
                        rerender_reason_fields=rerender_reason.fields,
                    )
                rerendered.add(chunk_id)
                _store_result(run_state, chunk_id, result)
            self._persist(run_state)

        self._report_stack_census(run_state)

        dead = run_state.dead_lettered
        if dead:
            logger.error(
                "Run %s finished with %d dead-lettered chunk(s): %s",
                run_state.run_id,
                len(dead),
                dead,
            )
        else:
            logger.info(
                "Run %s finished: all %d chunk(s) succeeded", run_state.run_id, len(chunk_ids)
            )
        return run_state

    # -- per-chunk retry loop ------------------------------------------------- #

    def _render_chunk(
        self,
        chunk_id: int,
        provider: WorkflowProvider,
        run_state: RunState,
        output_dir: Path,
    ) -> ChunkResult:
        errors: list[str] = []
        for attempt in range(1, self.max_render_attempts + 1):
            result, failure_class = self._attempt_chunk(
                chunk_id, provider, run_state, output_dir, attempt, errors
            )
            if result is not None:
                logger.info(
                    "Chunk %d rendered on attempt %d/%d",
                    chunk_id,
                    attempt,
                    self.max_render_attempts,
                )
                return replace(result, attempts=attempt, errors=tuple(errors))

            assert failure_class is not None  # for type checkers; always set on failure

            if failure_class in (_FailureClass.DISK_FULL, _FailureClass.FATAL):
                logger.error(
                    "Chunk %d: non-retryable failure (%s) on attempt %d -- dead-lettering "
                    "immediately without further retries",
                    chunk_id,
                    failure_class.value,
                    attempt,
                )
                return self._dead_letter(chunk_id, attempt, errors)

            # Issue #24: persist everything that has already rendered BEFORE
            # touching a ComfyUI that has just failed to answer. The recovery
            # sequence below is two HTTP calls to a server that may be wedged
            # -- they are bounded now (``execution.DEFAULT_HTTP_TIMEOUT_SECONDS``),
            # but a host in the 2026-08-07 state can also take the whole
            # process down with it, and every chunk rendered in the hours
            # before this one must already be on disk when it does. The
            # normal per-chunk persist happens after ``_render_chunk``
            # returns, which is exactly the point this path may never reach.
            self._persist(run_state)
            self._recover(chunk_id, attempt)

            if attempt >= self.max_render_attempts:
                logger.error(
                    "Chunk %d exhausted all %d attempt(s) -- dead-lettering",
                    chunk_id,
                    self.max_render_attempts,
                )
                return self._dead_letter(chunk_id, attempt, errors)

            self._backoff(attempt)

        # Unreachable given the loop bounds above; kept for type-checker sanity.
        return self._dead_letter(chunk_id, self.max_render_attempts, errors)

    def _attempt_chunk(
        self,
        chunk_id: int,
        provider: WorkflowProvider,
        run_state: RunState,
        output_dir: Path,
        attempt: int,
        errors: list[str],
    ) -> tuple[ChunkResult | None, _FailureClass | None]:
        try:
            workflow = provider(chunk_id, run_state)
        except Exception as exc:  # noqa: BLE001 -- a provider bug must not kill the run
            logger.exception(
                "WorkflowProvider raised for chunk_id=%d attempt=%d/%d",
                chunk_id,
                attempt,
                self.max_render_attempts,
            )
            errors.append(f"attempt {attempt}: provider raised {type(exc).__name__}: {exc}")
            return None, _classify_failure(exc)

        try:
            result = self.execution_client.execute(workflow, chunk_id, output_dir)
        except Exception as exc:  # noqa: BLE001 -- classified below, never left uncaught
            failure_class = _classify_failure(exc)
            if isinstance(exc, WebSocketTimeoutError):
                logger.error(
                    "Watchdog timeout fired for chunk_id=%d attempt=%d/%d "
                    "(no WS signal within %.1fs): %s",
                    chunk_id,
                    attempt,
                    self.max_render_attempts,
                    self.watchdog_timeout_seconds,
                    exc,
                )
            else:
                logger.error(
                    "Chunk %d attempt %d/%d failed (%s, %s): %s",
                    chunk_id,
                    attempt,
                    self.max_render_attempts,
                    failure_class.value,
                    type(exc).__name__,
                    exc,
                )
            errors.append(f"attempt {attempt}: {type(exc).__name__}: {exc}")
            return None, failure_class
        else:
            # Index-space guard: the client must report back the exact chunk
            # id it was asked to render. Deliberately outside the try/except
            # above so it is never swallowed into the retry path -- this is
            # a wiring bug, not a transient execution failure.
            _assert_chunk_id(chunk_id, result.chunk_id, context="ExecutionClient.execute() result")
            return result, None

    def _recover(self, chunk_id: int, attempt: int) -> None:
        """``POST /interrupt`` then ``POST /free``, both best-effort.

        **This is the path issue #24 breaks, and the reason both calls must be
        bounded.** The watchdog fires correctly on a silent H3 stage; what it
        hands control to is this method, whose two HTTP calls go to a ComfyUI
        whose worker is blocked inside a driver call. ``requests`` has no
        default timeout, so before
        :data:`~music_video_maker.execution.DEFAULT_HTTP_TIMEOUT_SECONDS`
        existed the ``interrupt()`` here could block for as long as the wedge
        lasted -- turning "one chunk failed, retry it" into a runner that
        never retried, never dead-lettered and never released the card.

        Neither call is expected to *work* on that path. ComfyUI cannot
        interrupt a thread stuck below Python, and no application-level
        recovery can: the only defence against the wedge itself is refusing to
        enter the over-committed state, which is what ``custody``'s floor,
        this class's between-chunk re-check and ``envelope`` do. What this
        method owes the run is to come back, fast, either way.
        """
        logger.warning(
            "Chunk %d attempt %d/%d: running recovery sequence (interrupt -> free)",
            chunk_id,
            attempt,
            self.max_render_attempts,
        )
        try:
            self.execution_client.interrupt()
        except Exception:  # noqa: BLE001 -- recovery must never mask the underlying failure
            logger.exception("Chunk %d: interrupt() raised during recovery", chunk_id)
        try:
            self.execution_client.free(unload_models=True)
        except Exception:  # noqa: BLE001
            logger.exception("Chunk %d: free() raised during recovery", chunk_id)

    def _backoff(self, attempt: int) -> None:
        delay = self.retry_backoff_seconds * (2 ** (attempt - 1))
        logger.info("Backing off %.2fs before retry attempt %d", delay, attempt + 1)
        self.sleeper(delay)

    def _dead_letter(self, chunk_id: int, attempts: int, errors: list[str]) -> ChunkResult:
        logger.error(
            "Chunk %d DEAD-LETTERED after %d attempt(s). Error history: %s",
            chunk_id,
            attempts,
            errors,
        )
        return ChunkResult(
            chunk_id=chunk_id,
            status=ChunkStatus.DEAD_LETTERED,
            video_file=None,
            prompt_id=None,
            attempts=attempts,
            errors=tuple(errors),
        )

    # -- resume ---------------------------------------------------------------- #

    def _reusable_cached_result(
        self,
        run_state: RunState,
        chunk_id: int,
        expected: ChunkFingerprint | None = None,
        *,
        quiet: bool = False,
        rerendered: AbstractSet[int] = frozenset(),
    ) -> tuple[ChunkResult | None, _RerenderReason | None]:
        """Return ``(cached_result, None)`` when ``chunk_id`` can be reused as
        ``CACHED``, or ``(None, reason)`` when it must re-render.

        ``reason`` (issue #36) is ``None`` for two different situations that
        this method deliberately does not distinguish -- see
        ``ChunkResult.rerender_reason``'s docstring for why collapsing them is
        the honest choice, not a missing case: a chunk with no reusable prior
        entry at all (nothing was rejected, there was nothing to reject), and
        the ``expected is None`` / content-tier-with-``ignore_prompt_changes``
        paths, which return a cached result rather than a rejection. The
        caller (``render_run``) attaches ``reason`` to the *freshly rendered*
        ``ChunkResult`` only when this method actually returns one -- it is
        never fabricated for a chunk that had nothing to compare against.
        """
        if chunk_id in self._force_chunk_ids:
            # A validation slice (cli --only-chunks) re-renders its chunks on
            # purpose: the reason is usually something no fingerprint can see,
            # like a fixed detector threshold. It still loads and preserves
            # every other chunk's result, so the slice augments the run state
            # rather than replacing it.
            logger.info("Chunk %d: re-rendering because it was explicitly selected", chunk_id)
            return None, _RerenderReason(_REASON_EXPLICIT_SELECTION)
        existing = run_state.results.get(chunk_id)
        if existing is None or existing.status not in (ChunkStatus.RENDERED, ChunkStatus.CACHED):
            # No reusable prior entry -- a brand new chunk, or one that
            # previously dead-lettered (always retried on resume). Neither is
            # a rejection: there was no cached result to reject.
            return None, None
        if existing.video_file is None or not Path(existing.video_file).exists():
            logger.warning(
                "Chunk %d was %s in the prior run state but video_file %s is missing on "
                "disk -- re-rendering instead of silently producing a run with a missing chunk",
                chunk_id,
                existing.status.value,
                existing.video_file,
            )
            return None, _RerenderReason(_REASON_VIDEO_MISSING)

        if expected is None:
            # No fingerprint to check against -- the caller was warned once, up
            # front, that identity cannot be verified this run.
            return _as_cached(existing), None

        stored = existing.fingerprint
        # ``quiet`` demotes the per-chunk detail to DEBUG when a single
        # whole-timeline summary has already been logged -- 39 near-identical
        # warnings bury the one line that explains what happened.
        log = logger.debug if quiet else logger.warning

        if stored is None:
            log(
                "Chunk %d has no recorded fingerprint in the prior run state, so there is no "
                "way to prove %s was rendered for this chunk's span -- re-rendering rather "
                "than risking a silently desynced video",
                chunk_id,
                existing.video_file,
            )
            return None, _RerenderReason(_REASON_NO_FINGERPRINT)

        if chain_reuse_blocked(stored.chained_from, rerendered):
            # Issue #28: not escapable via ignore_prompt_changes -- this is
            # not a content preference, it is a dependency on pixels that no
            # longer exist. Reusing it puts a hard visual cut exactly where
            # the chain was supposed to remove one.
            log(
                "Chunk %d was chained from chunk %d's last frame, and chunk %d re-rendered "
                "this run -- the footage this chunk was seeded from no longer exists, so it "
                "re-renders too",
                chunk_id,
                stored.chained_from,
                stored.chained_from,
            )
            return None, _RerenderReason(_REASON_CHAIN_BLOCKED, fields=("chained_from",))

        conditioning = expected.conditioning_differences(stored)
        if conditioning:
            # Never escapable. Each field in this tier is some run's experiment
            # variable: the conditioning audio (#25, mix <-> stem), the encoder
            # that read the sentence (#39), the graph they were fed into (#45).
            # Reusing across any of them hands the comparison its control twice.
            #
            # The message names the *fields*, not a guess at which one moved --
            # it said "different conditioning audio" while the tier already held
            # the encoder too, so a #39 re-render was reported as an audio
            # change. A tier that grows must not keep describing itself by its
            # first member.
            log(
                "Chunk %d was rendered with different conditioning (%s) -- "
                "re-rendering; this is not escapable via resume_ignore_prompt_changes",
                chunk_id,
                _describe_changes(stored, expected, conditioning),
            )
            return None, _RerenderReason(_REASON_CONDITIONING_CHANGED, fields=conditioning)

        moved = expected.timeline_differences(stored)
        if moved:
            log(
                "Chunk %d was rendered for a different place in the song (%s) -- re-rendering; "
                "reusing it would put the clip at a moment it was never rendered for",
                chunk_id,
                _describe_changes(stored, expected, moved),
            )
            return None, _RerenderReason(_REASON_TIMELINE_CHANGED, fields=moved)

        # Issue #95. Checked here, between the tiers that always force and the
        # tier a flag can forgive, because it is neither: it forces only when
        # the operator asked. Ahead of the content tier so that
        # ``ignore_prompt_changes`` -- which returns a reused chunk -- cannot
        # forgive a stack difference the operator explicitly asked to refuse;
        # behind timeline and conditioning so a chunk that is wrong for a
        # second reason is still reported by the more actionable one.
        if self.require_same_stack and (stack := expected.stack_differences(stored)):
            log(
                "Chunk %d was rendered by a different stack (%s) and "
                "resume_require_same_stack is set -- re-rendering. Unset it to reuse it and "
                "have the run report the mix instead (issue #95)",
                chunk_id,
                _describe_changes(stored, expected, stack),
            )
            return None, _RerenderReason(_REASON_STACK_CHANGED, fields=stack)

        changed = expected.content_differences(stored)
        if changed:
            description = _describe_changes(stored, expected, changed)
            if self.ignore_prompt_changes:
                logger.info(
                    "Chunk %d covers the same span but its content changed (%s); reusing the "
                    "existing video anyway because resume_ignore_prompt_changes is set -- this "
                    "chunk does NOT reflect the current config",
                    chunk_id,
                    description,
                )
                # Deliberately keeps ``existing.fingerprint``: the state file
                # must keep recording what the video was really rendered from,
                # or a later run without the flag would believe it matches.
                return _as_cached(existing), None
            log(
                "Chunk %d covers the same span but no longer matches the configured prompt, "
                "cast or noise seed (%s) -- re-rendering. Set resume_ignore_prompt_changes "
                "(or pass --ignore-prompt-changes) to reuse it as-is instead",
                chunk_id,
                description,
            )
            return None, _RerenderReason(_REASON_CONTENT_CHANGED, fields=changed)

        return _as_cached(existing), None

    def _report_stack_census(self, run_state: RunState) -> None:
        """Say which render stack(s) the chunks in ``run_state`` came from
        (issue #95) -- the reportable tier's entire mechanism.

        Counted over **every** succeeded result in the state file, not just
        the chunk ids this invocation rendered. The state file is what Stage 5
        assembles from, so a slice or a ``--resume`` that touched three chunks
        still has to account for the other seventy-seven; reporting only what
        this invocation looked at would report a mixed video as single-stack
        precisely on the run that mixed it.

        Three outcomes and each is said differently, because they are not
        degrees of one thing: one known stack is a fact worth one INFO line
        (a run's own provenance, in the log beside its chunks); more than one
        is a WARNING naming each stack and its chunk count, because a
        2026-09-20 A/B measured the same chunk re-rendering to different
        pixels across an upgrade; and chunks whose stack was never recorded
        are counted and named as unknown in either case, never folded into
        "the same as this run" and never counted as a second stack.
        """
        counts: dict[str, int] = {}
        unknown = 0
        for result in run_state.results.values():
            if not result.succeeded:
                continue
            label = result.fingerprint.stack_label if result.fingerprint is not None else None
            if label is None:
                unknown += 1
            else:
                counts[label] = counts.get(label, 0) + 1

        if not counts and not unknown:
            return

        unknown_clause = (
            f"; stack unknown for {unknown} chunk(s) (rendered before the stack was recorded, "
            "or by a server that would not say)"
            if unknown
            else ""
        )
        if len(counts) > 1:
            logger.warning(
                "THIS RUN'S CHUNKS COME FROM %d DIFFERENT RENDER STACKS: %s%s. The same chunk "
                "re-rendered across a ComfyUI/torch upgrade at an identical config and seed "
                "produced a different take (measured 2026-09-20), so the finished video mixes "
                "them. Nothing is re-rendered for this -- set resume_require_same_stack to "
                "re-render the chunks from the other stack(s), or accept the mix (issue #95)",
                len(counts),
                ", ".join(
                    f"{label}: {count} chunk(s)" for label, count in sorted(counts.items())
                ),
                unknown_clause,
            )
            return
        if counts:
            label, count = next(iter(counts.items()))
            logger.info(
                "Render stack for this run's chunks: %s (%d chunk(s))%s",
                label,
                count,
                unknown_clause,
            )
            return
        logger.info(
            "Render stack unrecorded for all %d chunk(s) in this run's state file (issue #95)",
            unknown,
        )

    def _report_timeline_change(
        self,
        run_state: RunState,
        chunk_ids: Sequence[int],
        fingerprints: Mapping[int, ChunkFingerprint] | None,
    ) -> bool:
        """Log one summary when the *whole* timeline moved; return whether it did.

        A lyrics edit does not move one chunk, it moves every chunk after the
        edit. Reporting that as 38 separate warnings hides the single fact that
        matters, so the wholesale case gets one line and the per-chunk detail
        drops to DEBUG.
        """
        if fingerprints is None:
            logger.warning(
                "Resuming without per-chunk fingerprints: cached chunks cannot be verified "
                "against the current chunk timeline, so a change to the lyrics, alignment, "
                "chunk bounds or resolution since the last run would go undetected"
            )
            return False

        comparable = [
            chunk_id
            for chunk_id in chunk_ids
            if (result := run_state.results.get(chunk_id)) is not None and result.succeeded
        ]
        moved = [
            chunk_id
            for chunk_id in comparable
            if (stored := run_state.results[chunk_id].fingerprint) is None
            or fingerprints[chunk_id].timeline_differences(stored)
        ]
        orphaned = sorted(set(run_state.results) - set(chunk_ids))

        # Majority-moved, not "any moved": one moved chunk is best reported
        # against the chunk itself. ``max(1, ...)`` keeps a 1- or 2-chunk run
        # out of the summary path, where per-chunk detail is more useful.
        if not moved or len(moved) <= max(1, len(comparable) // 2):
            if orphaned:
                logger.warning(
                    "Prior run state has %d chunk id(s) this run does not render at all: %s "
                    "-- the timeline is shorter than it was; those entries are ignored",
                    len(orphaned),
                    orphaned,
                )
            return False

        logger.error(
            "THE CHUNK TIMELINE HAS CHANGED since run %s: %d of %d comparable chunk(s) no "
            "longer cover the span they were rendered for (e.g. chunk %d: %s)%s. Those chunks "
            "will be re-rendered -- reusing them would assemble a silently desynced video. "
            "Per-chunk detail is at DEBUG. Usual causes: the lyrics file, the alignment "
            "model, the chunk duration bounds, instrumental_coverage, or the master audio "
            "changed since the run being resumed",
            run_state.run_id,
            len(moved),
            len(comparable),
            moved[0],
            _describe_first_change(run_state, fingerprints, moved[0]),
            (
                f"; {len(orphaned)} prior chunk id(s) are no longer rendered at all"
                if orphaned
                else ""
            ),
        )
        return True

    def _load_or_init_run_state(self, *, resume: bool) -> RunState:
        if resume and self.run_state_file.exists():
            try:
                loaded = self._read_run_state(self.run_state_file)
            except RunStateSchemaError:
                logger.exception(
                    "Run state file %s was written by a different schema version -- refusing "
                    "to reuse chunks it cannot prove belong to this timeline. Starting a fresh "
                    "run: every chunk will be re-rendered",
                    self.run_state_file,
                )
                return self._new_run_state()
            except ChunkIdMismatchError:
                logger.exception(
                    "Run state file %s failed the chunk-id index-space guard -- refusing to "
                    "trust it, starting a fresh run instead",
                    self.run_state_file,
                )
                return self._new_run_state()
            except Exception:
                logger.exception(
                    "Failed to load run state from %s -- starting a fresh run instead",
                    self.run_state_file,
                )
                return self._new_run_state()
            else:
                logger.info(
                    "Resuming run %s from %s (%d prior result(s))",
                    loaded.run_id,
                    self.run_state_file,
                    len(loaded.results),
                )
                # Issue #36: a VramStopEvent describes the invocation that
                # stopped, not this one. Carried forward, it would be
                # re-persisted by a healthy resume and a poller would report
                # the run stopped while it renders.
                loaded.vram_stop = None
                return loaded

        if resume:
            logger.warning(
                "resume=True but no run state file found at %s -- starting a fresh run",
                self.run_state_file,
            )
        return self._new_run_state()

    def _new_run_state(self) -> RunState:
        return RunState(run_id=self.run_id or str(uuid.uuid4()))

    def _read_run_state(self, path: Path) -> RunState:
        # Thin wrapper over the public loader (issue #36) -- kept as its own
        # method rather than inlined at the one call site because
        # ``_load_or_init_run_state`` catches specific exceptions out of it
        # by name, which reads better against a method than a bare module
        # function call.
        return load_run_state(path)

    def _persist(self, run_state: RunState) -> None:
        path = self.run_state_file
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = path.with_name(f".{path.name}.tmp-{os.getpid()}")
            payload = json.dumps(dump_run_state(run_state), indent=2)
            tmp_path.write_text(payload, encoding="utf-8")
            os.replace(tmp_path, path)
            logger.debug(
                "Persisted run state run_id=%s to %s (%d result(s))",
                run_state.run_id,
                path,
                len(run_state.results),
            )
        except OSError:
            logger.exception(
                "Failed to persist run state run_id=%s to %s -- resume from this point may "
                "not be possible",
                run_state.run_id,
                path,
            )

    # -- between-chunk VRAM re-check (issue #23) ---------------------------------- #

    def _check_vram_before_chunk(self, chunk_id: int, run_state: RunState) -> float | None:
        """Re-read free VRAM immediately before submitting ``chunk_id``.

        Returns the reading taken (or ``None`` when no probe is injected, or
        the probe raised, or returned ``None`` itself) so the caller can
        record it on that chunk's ``ChunkResult.free_vram_gb_before`` (issue
        #36) -- this method's return value *is* that field, for the one
        chunk it is called for.

        No-op when ``vram_probe`` is unset (default). Below the floor:
        record :class:`~music_video_maker.contracts.VramStopEvent` on
        ``run_state`` (issue #36 -- ``chunk_id`` never gets a ``ChunkResult``
        on this path, so the reading that stopped the run has no per-chunk
        home; see that class's docstring), persist ``run_state`` (everything
        rendered so far) and raise :class:`VramBelowFloorError` -- never
        return a partial ``RunState`` that looks complete, since Stage 5
        would then assemble a truncated, desynced video with no error
        anywhere. Unreadable: log and continue, a best-effort check must not
        block a run over its own flakiness.
        """
        if self.vram_probe is None:
            return None

        try:
            free_gb = self.vram_probe()
        except Exception as exc:  # noqa: BLE001 -- a best-effort check must not kill the run
            logger.exception(
                "Pre-chunk VRAM check for chunk %d raised %s -- treating it as an unreadable "
                "reading and continuing; the probe is best-effort and must not fail a run "
                "over its own flakiness",
                chunk_id,
                type(exc).__name__,
            )
            return None

        if free_gb is None:
            logger.info(
                "Pre-chunk VRAM check for chunk %d: reading unavailable -- continuing without "
                "blocking (a best-effort check must not fail the run over its own flakiness)",
                chunk_id,
            )
            return None

        floor = self.between_chunk_min_free_vram_gb
        logger.info(
            "Pre-chunk VRAM check for chunk %d: %.2f GB free%s",
            chunk_id,
            free_gb,
            f" (abort below {floor:.2f} GB)" if floor is not None else " (reporting only)",
        )

        if floor is not None and free_gb < floor:
            run_state.vram_stop = VramStopEvent(
                chunk_id=chunk_id, free_vram_gb=free_gb, floor_gb=floor
            )
            self._persist(run_state)
            message = (
                f"free VRAM dropped to {free_gb:.2f} GB before chunk {chunk_id} "
                f"(need >= {floor:.2f} GB). This reading cannot say whose memory it is: "
                f"another process may have claimed the card, or this run's own resident "
                f"weights may leave less than the floor on this stack (0.82 GB with no other "
                f"tenant, ComfyUI 0.35.1 / torch 2.14, 2026-09-20) -- if so, set "
                f"release_vram_between_chunks. Refusing to submit chunk {chunk_id}: staging "
                f"H3's weights onto a contended card can go silent instead of raising CUDA "
                f"OOM and wedge the host (issue #23). Run state through the last completed "
                f"chunk has been persisted -- re-run with --resume once the card is free again."
            )
            logger.error("%s", message)
            raise VramBelowFloorError(message)

        return free_gb

    def _release_and_wait(self, chunk_id: int, run_state: RunState) -> float | None:
        """Release ComfyUI's models, then wait for the card to read cold again.

        Returns the reading that cleared :attr:`min_free_vram_gb` (recorded as
        the chunk's ``free_vram_gb_before``). A release that raises is logged,
        not fatal -- the reading is the evidence, not the POST. Polls
        ``/system_stats`` because nothing announces memory coming back; this is
        not execution tracking, which stays event-driven. If the card has not
        come back within :attr:`release_wait_seconds`, our own weights are
        gone and something else holds the memory: stop exactly as the floor
        check does, with the cold floor recorded as ``floor_gb``.
        """
        assert self.vram_releaser is not None
        try:
            self.vram_releaser()
        except Exception as exc:  # noqa: BLE001 -- the reading below decides, not the POST
            logger.warning(
                "Releasing ComfyUI's models before chunk %d failed (%s: %s) -- waiting for the "
                "free-VRAM reading anyway, which is what decides",
                chunk_id,
                type(exc).__name__,
                exc,
            )
        self._staged_since_release = False
        if self.vram_probe is None:
            return None

        floor = self.min_free_vram_gb
        waited = 0.0
        while True:
            try:
                free_gb = self.vram_probe()
            except Exception as exc:  # noqa: BLE001 -- best-effort, as in the floor check
                logger.exception(
                    "VRAM reading after release for chunk %d raised %s -- continuing unverified",
                    chunk_id,
                    type(exc).__name__,
                )
                return None
            if free_gb is None:
                logger.info(
                    "VRAM reading after release for chunk %d unavailable -- continuing unverified",
                    chunk_id,
                )
                return None
            if free_gb >= floor:
                logger.info(
                    "Pre-chunk VRAM check for chunk %d: %.2f GB free after release, %.0fs wait "
                    "(need >= %.2f GB)",
                    chunk_id,
                    free_gb,
                    waited,
                    floor,
                )
                return free_gb
            if waited >= self.release_wait_seconds:
                break
            self.sleeper(self.release_poll_seconds)
            waited += self.release_poll_seconds

        run_state.vram_stop = VramStopEvent(chunk_id=chunk_id, free_vram_gb=free_gb, floor_gb=floor)
        self._persist(run_state)
        message = (
            f"only {free_gb:.2f} GB free before chunk {chunk_id}, {waited:.0f}s after releasing "
            f"this run's own models (need >= {floor:.2f} GB, the cold-card floor) -- another "
            f"process is holding the card. Refusing to submit chunk {chunk_id}: staging H3's "
            f"weights onto a contended card can go silent and wedge the host (issue #23). Run "
            f"state through the last completed chunk has been persisted -- re-run with --resume "
            f"once the card is free again."
        )
        logger.error("%s", message)
        raise VramBelowFloorError(message)

    # -- pre-flight disk check --------------------------------------------------- #

    def _preflight_disk_check(self, output_dir: Path) -> None:
        preflight_disk_check(
            output_dir,
            min_free_disk_gb=self.min_free_disk_gb,
            disk_usage=self.disk_usage,
        )


def _describe_changes(
    stored: ChunkFingerprint, expected: ChunkFingerprint, fields: Sequence[str]
) -> str:
    """``"start 0.0 -> 3.25, end 6.0 -> 9.25"`` -- name the field *and* both
    values, so the log says what actually changed rather than just that
    something did."""
    return ", ".join(f"{f} {getattr(stored, f)!r} -> {getattr(expected, f)!r}" for f in fields)


def _describe_first_change(
    run_state: RunState, fingerprints: Mapping[int, ChunkFingerprint], chunk_id: int
) -> str:
    stored = run_state.results[chunk_id].fingerprint
    if stored is None:
        return "no fingerprint recorded"
    expected = fingerprints[chunk_id]
    return _describe_changes(stored, expected, expected.timeline_differences(stored))


def _store_result(run_state: RunState, chunk_id: int, result: ChunkResult) -> None:
    """Write ``result`` into ``run_state.results[chunk_id]``, guarding that
    the dict key and ``ChunkResult.chunk_id`` agree (index-space guard)."""
    _assert_chunk_id(chunk_id, result.chunk_id, context="RunState.results write")
    run_state.results[chunk_id] = result


__all__ = [
    "RUN_STATE_SCHEMA_VERSION",
    "ChunkIdMismatchError",
    "DiskPreflightError",
    "DiskUsage",
    "ResilienceError",
    "ResilientRunner",
    "RunStateSchemaError",
    "Sleeper",
    "VramBelowFloorError",
    "VramProbe",
    "WorkflowProvider",
    "dump_run_state",
    "load_run_state",
    "preflight_disk_check",
]
