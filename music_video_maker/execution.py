"""Stage 4b: execution client (issue #9).

Submits a mutated MiniMax H3 workflow to ComfyUI's ``/prompt`` endpoint, then
monitors the render over ComfyUI's WebSocket event stream to completion
(event-driven -- **never** sleep-polling), and finally retrieves the
generated video through ``/history`` + ``/view``.

Every I/O seam is injectable so the whole client is testable offline against
``tests/harness/ws.ScriptedWebSocket`` and
``tests/harness/comfyui_mock.FakeComfyUISession`` (issue #16):

* ``session`` -- a ``requests.Session``-shaped object for the HTTP calls.
* ``ws_factory`` -- a ``websocket.create_connection(url, **kwargs) -> ws``-shaped
  callable for the WebSocket.
* ``client_id`` -- normally a UUID4, overridable for deterministic tests.
* ``clock`` -- a zero-arg monotonic clock for deterministic ``render_seconds``.

The WebSocket is how a completion is *witnessed*, not how it happens (issue
#43). If the socket dies mid-render -- the host slept, the tailnet blipped --
ComfyUI keeps going, finishes the prompt and writes the mp4, and a client that
equated "I lost the socket" with "the render failed" would re-render work
already sitting on the server. So a transport failure is investigated against
``/history`` before it is believed; only a prompt with no completed video
output surfaces as a failure, and then as the *original* transport exception,
because that is what issue #10's state machine classifies retries by. See
``ComfyUIExecutionClient._reconcile_after_transport_failure``.

The reply to the submission can be lost too, and it is the only thing that
names the job -- unless the caller named it first. ``execute(...,
job_token=...)`` sends a UUID as the job's ``prompt_id`` and again inside its
``extra_data``, so the job can be looked up (``find_job``, and
``python -m music_video_maker.joblookup``). A token names one sending: the
server is asked before it is used, and a token it already knows is refused
(:class:`JobTokenInUseError`). When the reply to such a submission is lost, the
job is looked up once and never submitted a second time; if that does not
settle it, :class:`SubmissionUnresolvedError`. Without a token nothing changes.

Scope note (issue #9 vs issue #10): this module is happy-path-plus-basic-errors
only. Watchdog timeouts, OOM recovery, retries, and dead-lettering are the
resilience state machine built in issue #10 -- but the seams it needs already
exist here: ``interrupt()`` / ``free()`` are implemented, ``settimeout`` is
configurable via the constructor, and every failure mode surfaces as a
distinct, typed exception (see the hierarchy below) so #10 can dispatch on
``except`` clauses instead of string-matching messages.
"""

from __future__ import annotations

import json
import logging
import re
import socket
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import requests
import websocket
from websocket import WebSocketConnectionClosedException, WebSocketTimeoutException

from music_video_maker.config import DEFAULT_COMFYUI_URL
from music_video_maker.contracts import ChunkResult, ChunkStatus, Workflow

logger = logging.getLogger(__name__)

# Injectable seams -- see module docstring.
WSFactory = Callable[..., Any]
Clock = Callable[[], float]

_VIDEO_EXTENSION = ".mp4"

HISTORY_LOOKUP_ITEMS = 64
"""How many of the newest history entries :meth:`ComfyUIExecutionClient.find_job`
searches when no entry is filed under the token itself (a server that does not
take a caller's id)."""

DEFAULT_HTTP_TIMEOUT_SECONDS = 60.0
"""Socket timeout for every HTTP call this client makes (issue #24).

``requests`` has **no default timeout**: a call without one blocks until the
peer answers or the kernel gives up, which on a wedged host is never. That is
not a theoretical problem here -- it is issue #24's own recovery path. When H3
stages onto a contended card and goes silent, the watchdog fires correctly,
``resilience.ResilientRunner._recover`` runs, and ``POST /interrupt`` goes to a
ComfyUI whose worker is stuck inside a driver call below Python. Without a
timeout the *orchestrator* then blocks forever too: the retry never happens,
the chunk is never dead-lettered, and GPU custody is never released. One
unrecoverable failure on the card would have become an unrecoverable failure
in the process built to survive it.

60 s is generous on purpose, and safe for the big one: ``requests``' timeout
is a *between-bytes* socket deadline, not a total-duration budget, so a slow
``GET /view`` of a several-hundred-megabyte mp4 is never cut off for taking a
long time -- only for going silent for a minute. The genuinely long wait in a
render is the WebSocket's, which has its own ``ws_timeout`` watchdog and is
untouched by this.
"""

# --------------------------------------------------------------------------- #
# TCP keepalive tuning (issue #43 item 3) -- bounding dead-peer detection.
#
# ``ws_timeout`` (recv()'s own SO_RCVTIMEO-style deadline) only fires when
# *our process* gets scheduled to notice it has elapsed. On 2026-08-10 the
# Mac slept mid-render: nothing ran recv()'s clock, and without any OS-level
# keepalive the kernel eventually gave up on its own schedule -- observed at
# ~3.5h against a configured 900s watchdog, roughly 14x the intended window.
# TCP keepalive (plus TCP_USER_TIMEOUT where the platform has it) makes the
# *kernel* itself notice the dead peer -- on wake, independent of whether our
# process is scheduled at all -- and return ETIMEDOUT/ECONNRESET from the
# blocked recv() within a bounded multiple of ws_timeout, instead of at
# whatever the platform's default retransmission ceiling happens to be.
#
# Fractions chosen: idle time and probe interval are each 1/3 of ws_timeout,
# with 3 probes after the idle period. Worst case before the kernel gives up:
#   idle + interval * count = ws_timeout/3 + ws_timeout = (4/3) * ws_timeout
# -- about 1.33x the configured watchdog window, not an OS default measured
# in hours. TCP_USER_TIMEOUT (Linux only) is set to that same bound directly,
# in milliseconds, as a second and independent cap on how long the kernel
# will wait for an ACK before declaring the connection dead.
_KEEPALIVE_FRACTION = 1 / 3
_KEEPALIVE_PROBE_COUNT = 3
_MIN_KEEPALIVE_SECONDS = 1


# --------------------------------------------------------------------------- #
# Typed exception hierarchy -- issue #10 dispatches on these, not on message
# text. Keep additions here in sync with the docstring above.
# --------------------------------------------------------------------------- #


class ExecutionError(RuntimeError):
    """Base class for every Stage 4b execution failure."""


class PromptSubmissionError(ExecutionError):
    """``POST /prompt`` was rejected by ComfyUI's graph validator, or the
    request/response itself was malformed (no ``prompt_id``)."""

    def __init__(self, message: str, *, node_errors: dict[str, Any] | None = None) -> None:
        self.node_errors: dict[str, Any] = node_errors or {}
        super().__init__(message)


class JobTokenInUseError(PromptSubmissionError):
    """The job token already names a job on the server, so nothing was sent. A
    token names one sending: send again under a new one, and only after looking
    at what the old one did."""


class WebSocketMonitoringError(ExecutionError):
    """Base class for WebSocket-transport failures while monitoring a render."""


class WebSocketTimeoutError(WebSocketMonitoringError):
    """``recv()`` raised ``websocket.WebSocketTimeoutException`` (watchdog fires
    here in issue #10; this module never sets a watchdog timeout itself, only
    exposes ``ws_timeout`` for #10 to configure)."""


class WebSocketDisconnectedError(WebSocketMonitoringError):
    """The WebSocket connection was lost mid-render."""


class WorkflowExecutionError(ExecutionError):
    """ComfyUI reported an ``execution_error`` WS message (e.g. CUDA OOM)."""

    def __init__(
        self,
        message: str,
        *,
        node_id: str | None,
        node_type: str | None,
        exception_type: str | None,
        exception_message: str | None,
    ) -> None:
        self.node_id = node_id
        self.node_type = node_type
        self.exception_type = exception_type
        self.message = exception_message
        super().__init__(message)


class HistoryError(ExecutionError):
    """``GET /history/{prompt_id}`` had no usable video output."""


class OutputRetrievalError(ExecutionError):
    """``GET /view`` failed, returned no bytes, or the video could not be
    written to disk."""


class SubmissionUnresolvedError(ExecutionError):
    """A submission carrying a job token was not answered, and looking the job
    up did not settle what became of it. Nothing was sent again, and nothing
    should be until the job is looked up again: this must never be retried."""


class JobLookupError(ExecutionError):
    """A job could not be looked up. A failed lookup is never "not found"."""


@dataclass(frozen=True)
class JobSighting:
    """What one :meth:`ComfyUIExecutionClient.find_job` saw."""

    token: str
    state: str
    """``"queued"`` | ``"running"`` | ``"finished"`` | ``"failed"`` |
    ``"not found"``."""
    prompt_ids: tuple[str, ...]
    """The server's id of every job carrying the token, in the order found.
    More than one means the job was submitted more than once."""


_JOB_TOKEN_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def valid_job_token(token: object) -> bool:
    """Whether ``token`` is a UUID in canonical lowercase hyphenated form, the
    only form the server takes as a job's id."""
    return isinstance(token, str) and _JOB_TOKEN_RE.fullmatch(token) is not None


class _ReplyLost(PromptSubmissionError):
    """The fate of a submission that carried a token is not known. Raised by
    ``_submit`` and always caught by ``execute``."""


def _default_client_id() -> str:
    return str(uuid.uuid4())


class ComfyUIExecutionClient:
    """Stage 4b implementation of ``contracts.ExecutionClient``."""

    def __init__(
        self,
        base_url: str = DEFAULT_COMFYUI_URL,
        *,
        session: requests.Session | None = None,
        ws_factory: WSFactory | None = None,
        client_id: str | None = None,
        clock: Clock = time.monotonic,
        ws_timeout: float | None = 300.0,
        http_timeout: float | None = DEFAULT_HTTP_TIMEOUT_SECONDS,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.session = session if session is not None else requests.Session()
        self.ws_factory = ws_factory if ws_factory is not None else websocket.create_connection
        self.client_id = client_id if client_id is not None else _default_client_id()
        self.clock = clock
        self.ws_timeout = ws_timeout
        self.http_timeout = http_timeout
        """Seconds, passed to every ``requests`` call below. ``None`` restores
        the library default of waiting forever, which issue #24 is about --
        only a test that wants to prove the kwarg is threaded should set it."""

    # -- public API (contracts.ExecutionClient) ------------------------------ #

    def execute(
        self,
        workflow: Workflow,
        chunk_id: int,
        output_dir: Path,
        *,
        job_token: str | None = None,
    ) -> ChunkResult:
        """Submit ``workflow``, watch it to completion and write its video.

        ``job_token`` (a UUID in canonical lowercase hyphenated form, else
        ``ValueError`` before anything is opened or sent) names the job before
        the server does. It makes a lost reply recoverable: see
        :class:`SubmissionUnresolvedError` for the case where it is not.

        A token names one sending. :meth:`find_job` is asked before anything is
        posted: a token the server already knows raises
        :class:`JobTokenInUseError`, and a lookup that fails raises its
        :class:`JobLookupError`, both with nothing sent. So a job found under
        the token afterwards is the one this call sent.

        After any error from a call that had a token, look the token up
        (:meth:`find_job`, or ``python -m music_video_maker.joblookup``) before
        sending anything: the job may be queued, running or finished.
        """
        if job_token is not None and not valid_job_token(job_token):
            raise ValueError(
                f"job_token must be a UUID in canonical lowercase hyphenated form, "
                f"not {job_token!r}"
            )

        if job_token is not None:
            seen = self.find_job(job_token)
            if seen.state != "not found":
                raise JobTokenInUseError(
                    f"job token {job_token} already names a job on the server (state "
                    f"{seen.state}; ids {', '.join(seen.prompt_ids)}) -- nothing was sent"
                )

        # Issue #48: the socket is opened *before* the prompt is submitted.
        # ComfyUI's WS stream is per-client (clientId), not per-prompt, so
        # connecting first is safe -- and on an idle queue it is necessary:
        # ComfyUI can start executing the instant POST /prompt is accepted,
        # emitting execution_start before a socket opened afterward would
        # ever connect, which is why render_seconds was None on every render
        # this project has ever done.
        ws_url = self._ws_url()
        logger.info("Opening WebSocket %s for chunk_id=%d", ws_url, chunk_id)
        ws = self.ws_factory(ws_url)
        ws.settimeout(self.ws_timeout)
        self._configure_tcp_keepalive(ws)

        found_finished: str | None = None
        try:
            prompt_id = self._submit(workflow, job_token)
        except _ReplyLost as lost:
            try:
                sighting = self._resolve_lost_reply(job_token, lost)
            except BaseException:
                self._close_ws(ws, "<unresolved>")
                raise
            prompt_id = sighting.prompt_ids[0]
            if sighting.state == "finished":
                found_finished = (
                    f"the reply to the submission was lost ({lost}); job {prompt_id} "
                    f"was found finished"
                )
        except PromptSubmissionError:
            self._close_ws(ws, "<unsubmitted>")
            raise

        transport_failure: WebSocketMonitoringError | None = None
        render_start = None
        try:
            if found_finished is None:
                logger.info("Monitoring prompt_id=%s for chunk_id=%d", prompt_id, chunk_id)
                render_start = self._monitor(ws, prompt_id)
        except WebSocketMonitoringError as exc:
            # Issue #43: losing the socket says nothing about whether the
            # *render* failed. Ask ComfyUI before writing the attempt off --
            # see _reconcile_after_transport_failure.
            self._reconcile_after_transport_failure(prompt_id, chunk_id, exc)
            transport_failure = exc
        finally:
            self._close_ws(ws, prompt_id)

        # Unknown, not zero: with the socket gone the completion was never
        # witnessed, and a fabricated duration would poison the only render-cost
        # measurements this project has.
        render_seconds = None if render_start is None else self.clock() - render_start

        video_meta = self._fetch_history_video(prompt_id)
        video_bytes = self._fetch_view_bytes(prompt_id, video_meta)
        video_path = self._write_video(output_dir, chunk_id, video_bytes)

        result = ChunkResult(
            chunk_id=chunk_id,
            status=ChunkStatus.RENDERED,
            video_file=video_path,
            prompt_id=prompt_id,
            attempts=1,
            errors=tuple(
                str(note) for note in (found_finished, transport_failure) if note is not None
            ),
            render_seconds=render_seconds,
        )
        logger.info(
            "Chunk %d rendered%s: prompt_id=%s video_file=%s render_seconds=%s",
            chunk_id,
            "" if transport_failure is None else " (reconciled from /history)",
            prompt_id,
            video_path,
            render_seconds,
        )
        return result

    def _reconcile_after_transport_failure(
        self, prompt_id: str, chunk_id: int, failure: WebSocketMonitoringError
    ) -> None:
        """Decide whether a lost WebSocket actually cost us a render (issue #43).

        The WebSocket is how completion is *witnessed*, not how it happens.
        When the socket dies -- the host slept, the tailnet blipped, the lid
        closed -- ComfyUI carries on, finishes the prompt, and writes the mp4.
        Before this, that outcome was indistinguishable from a dead render:
        the attempt was written off, the recovery sequence ran, and the chunk
        was submitted again. On 2026-08-11 that cost two full re-renders of
        chunks ComfyUI had already completed and saved (see issue #43's table).

        So: consult ``/history/{prompt_id}``. A completed entry with a video
        output means the render succeeded and only the *reporting* failed --
        this returns, and :meth:`execute` proceeds to fetch and write exactly
        the output it would have fetched had the socket survived.

        Anything else re-raises ``failure`` -- the original transport error,
        deliberately, not the :class:`HistoryError` raised while looking. The
        resilience layer classifies retries by exception type
        (``WebSocketTimeoutError`` is the watchdog firing), and a chunk that
        genuinely did not render must reach that layer wearing the same
        exception it always did. The reconciliation attempt is an
        investigation, and an investigation that finds nothing must not change
        the diagnosis.
        """
        try:
            self._fetch_history_video(prompt_id)
        except HistoryError as history_exc:
            logger.warning(
                "Chunk %d: %s, and /history has no completed video for prompt_id=%s (%s) -- "
                "treating it as a real render failure",
                chunk_id,
                failure,
                prompt_id,
                history_exc,
            )
            raise failure from None
        logger.warning(
            "Chunk %d: %s, but ComfyUI had already completed prompt_id=%s -- harvesting the "
            "finished video from /history instead of re-rendering it (issue #43)",
            chunk_id,
            failure,
            prompt_id,
        )

    def find_job(self, token: str) -> JobSighting:
        """Look for every job carrying ``token``, by id or by
        ``extra_data["job_token"]``. Sends nothing but ``GET`` requests.

        Raises :class:`JobLookupError` when the server cannot be asked or its
        answer cannot be read: **a failed lookup is never "not found"**. And
        **"not found" is never "gone"**: a submission may still be on its way
        to a queue that looks empty, the server may have been restarted, and on
        a server that ignores a caller's id only the newest
        :data:`HISTORY_LOOKUP_ITEMS` history entries are searched.

        More than one id in the answer means the job was submitted more than
        once. But two jobs sent under one id may show as one id unless both are
        in the queue (and then only a WARNING says there are two): history is
        filed by id, so the later entry replaces the earlier. That is why
        :meth:`execute` refuses a token in use.
        """
        if not valid_job_token(token):
            raise ValueError(
                f"a job token is a UUID in canonical lowercase hyphenated form, not {token!r}"
            )

        queue = self._get_lookup_json("/queue")
        matches: dict[str, list[str]] = {}
        for queue_name in ("queue_running", "queue_pending"):
            jobs = queue.get(queue_name)
            if not isinstance(jobs, list):
                raise JobLookupError(f"GET /queue: {queue_name!r} is not a list")
            matches[queue_name] = [
                job[1] for job in jobs if _job_carries(job, token, "GET /queue")
            ]
        running = matches["queue_running"]
        pending = matches["queue_pending"]

        history = self._get_lookup_json(f"/history/{token}")
        source = f"GET /history/{token}"
        if not history:
            source = "GET /history"
            history = self._get_lookup_json(
                "/history", params={"max_items": HISTORY_LOOKUP_ITEMS}
            )
        past: list[str] = []
        succeeded = False
        for entry in history.values():
            job = entry.get("prompt") if isinstance(entry, dict) else None
            if not _job_carries(job, token, source):
                continue
            status = entry.get("status")
            if not isinstance(status, dict):
                raise JobLookupError(f"{source}: the entry for job {job[1]} has no status")
            past.append(job[1])
            if status.get("completed") is True and status.get("status_str") == "success":
                succeeded = True

        queued_ids = running + pending
        if len(set(queued_ids)) != len(queued_ids):
            logger.warning(
                "Job token %s: one job id is listed more than once in the queue -- it was "
                "submitted more than once",
                token,
            )
        if running:
            state = "running"
        elif pending:
            state = "queued"
        elif succeeded:
            state = "finished"
        elif past:
            state = "failed"
        else:
            state = "not found"
        return JobSighting(token, state, tuple(dict.fromkeys(queued_ids + past)))

    def _get_lookup_json(self, path: str, **kwargs: Any) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        try:
            response = self.session.get(url, timeout=self.http_timeout, **kwargs)
        except requests.RequestException as exc:
            raise JobLookupError(f"GET {path} request failed: {exc}") from exc
        if response.status_code != 200:
            raise JobLookupError(f"GET {path} returned status {response.status_code}")
        try:
            payload = response.json()
        except ValueError as exc:
            raise JobLookupError(f"GET {path} returned a non-JSON response") from exc
        if not isinstance(payload, dict):
            raise JobLookupError(f"GET {path} returned JSON that is not an object")
        return payload

    def _resolve_lost_reply(self, token: str, lost: PromptSubmissionError) -> JobSighting:
        """The reply to a submission carrying ``token`` did not arrive. Ask,
        once, what became of the job. Returns a sighting of exactly one job
        that is queued, running or finished; anything else raises, and nothing
        is posted."""
        logger.warning(
            "The reply to the submission of job token %s was lost (%s) -- looking the job up "
            "instead of sending it again",
            token,
            lost,
        )

        def unresolved(found: str) -> SubmissionUnresolvedError:
            message = (
                f"the reply to the submission of job token {token} was lost ({lost}) and "
                f"{found}. Nothing was sent again, and nothing should be until the job is "
                f"looked up again (python -m music_video_maker.joblookup {token})"
            )
            logger.error("%s", message)
            return SubmissionUnresolvedError(message)

        try:
            sighting = self.find_job(token)
        except Exception as exc:  # noqa: BLE001 -- any failure here leaves the fate unknown
            raise unresolved(f"the lookup failed: {exc}") from exc

        if len(sighting.prompt_ids) > 1:
            raise unresolved(
                f"{len(sighting.prompt_ids)} jobs carry the token "
                f"({', '.join(sighting.prompt_ids)}; state {sighting.state})"
            )
        if sighting.state == "not found":
            raise unresolved("the lookup answered: not found")
        if sighting.state == "failed":
            message = (
                f"ComfyUI execution failed for job {sighting.prompt_ids[0]} (token {token}), "
                f"found after the reply to its submission was lost"
            )
            logger.error("%s", message)
            raise WorkflowExecutionError(
                message,
                node_id=None,
                node_type=None,
                exception_type=None,
                exception_message=None,
            )
        logger.info(
            "Job token %s found %s as prompt_id=%s", token, sighting.state, sighting.prompt_ids[0]
        )
        return sighting

    def interrupt(self) -> None:
        url = f"{self.base_url}/interrupt"
        try:
            self.session.post(url, timeout=self.http_timeout)
            logger.info("Sent POST /interrupt to %s", self.base_url)
        except requests.RequestException as exc:
            logger.error("POST /interrupt to %s failed: %s", self.base_url, exc)

    def free(self, *, unload_models: bool = True) -> None:
        url = f"{self.base_url}/free"
        body = {"unload_models": unload_models, "free_memory": True}
        try:
            self.session.post(url, json=body, timeout=self.http_timeout)
            logger.info("Sent POST /free to %s (body=%s)", self.base_url, body)
        except requests.RequestException as exc:
            logger.error("POST /free to %s failed (body=%s): %s", self.base_url, body, exc)

    # -- submission ------------------------------------------------------------ #

    def _submit(self, workflow: Workflow, job_token: str | None = None) -> str:
        url = f"{self.base_url}/prompt"
        body: dict[str, Any] = {"prompt": workflow, "client_id": self.client_id}
        fate_unknown = PromptSubmissionError
        if job_token is not None:
            body["prompt_id"] = job_token
            body["extra_data"] = {"job_token": job_token}
            fate_unknown = _ReplyLost
        try:
            response = self.session.post(url, json=body, timeout=self.http_timeout)
        except requests.RequestException as exc:
            logger.error(
                "POST /prompt to %s failed for client_id=%s: %s", url, self.client_id, exc
            )
            raise fate_unknown(f"POST /prompt request failed: {exc}") from exc

        try:
            payload = response.json()
        except ValueError as exc:
            logger.error(
                "POST /prompt to %s returned a non-JSON body (status=%s)",
                url,
                getattr(response, "status_code", None),
            )
            raise fate_unknown("POST /prompt returned a non-JSON response") from exc

        if job_token is not None:
            return self._read_reply_to_named_job(job_token, response.status_code, payload)

        node_errors = payload.get("node_errors") or {}
        prompt_id = payload.get("prompt_id")
        if node_errors or not prompt_id:
            logger.error(
                "ComfyUI rejected /prompt submission for client_id=%s: node_errors=%s prompt_id=%s",
                self.client_id,
                node_errors,
                prompt_id,
            )
            raise PromptSubmissionError(
                f"ComfyUI rejected the workflow submission: {node_errors}",
                node_errors=node_errors,
            )

        logger.info("Submitted workflow: client_id=%s prompt_id=%s", self.client_id, prompt_id)
        return prompt_id

    def _read_reply_to_named_job(self, token: str, status: int, payload: Any) -> str:
        """The job's id, from the reply to a submission that carried ``token``.

        Only a reply that says so is a refusal (status 400, no ``prompt_id``,
        and ``node_errors`` or an ``error`` object with a string ``type``) and
        only a 200 with a string ``prompt_id`` is an acceptance -- with
        ``node_errors`` or without, since the server queues a partly valid
        graph and reports both. Anything else, a proxy's error included, says
        nothing about the queue: :class:`_ReplyLost`.
        """
        reply = payload if isinstance(payload, dict) else {}
        prompt_id = reply.get("prompt_id")
        node_errors = reply.get("node_errors")
        error = reply.get("error")

        if status == 200 and isinstance(prompt_id, str) and prompt_id:
            if node_errors:
                logger.warning(
                    "ComfyUI queued prompt_id=%s and reported node_errors: %s",
                    prompt_id,
                    node_errors,
                )
            if prompt_id != token:
                logger.warning(
                    "ComfyUI did not take the job token %s as the job's id and used "
                    "prompt_id=%s (an older server); the token is still in the job's "
                    "extra_data",
                    token,
                    prompt_id,
                )
            logger.info("Submitted workflow: client_id=%s prompt_id=%s", self.client_id, prompt_id)
            return prompt_id

        typed_error = isinstance(error, dict) and isinstance(error.get("type"), str)
        if status == 400 and not prompt_id and (node_errors or typed_error):
            logger.error(
                "ComfyUI refused the submission of job token %s: node_errors=%s error=%s",
                token,
                node_errors,
                error,
            )
            raise PromptSubmissionError(
                f"ComfyUI rejected the workflow submission: {node_errors or {}} (error: {error})",
                node_errors=node_errors,
            )

        raise _ReplyLost(
            f"POST /prompt answered status {status} with neither an acceptance nor a refusal"
        )

    # -- WebSocket monitoring ---------------------------------------------------- #

    def _ws_url(self) -> str:
        parsed = urlsplit(self.base_url)
        scheme = "wss" if parsed.scheme == "https" else "ws"
        return f"{scheme}://{parsed.netloc}/ws?clientId={self.client_id}"

    def _tcp_keepalive_timings(self, ws_timeout: float) -> dict[str, int]:
        """Derive keepalive idle/interval/count and the TCP_USER_TIMEOUT bound
        from the configured watchdog window. See the module-level comment
        above ``_KEEPALIVE_FRACTION`` for the arithmetic and why."""
        idle = max(_MIN_KEEPALIVE_SECONDS, round(ws_timeout * _KEEPALIVE_FRACTION))
        interval = max(_MIN_KEEPALIVE_SECONDS, round(ws_timeout * _KEEPALIVE_FRACTION))
        count = _KEEPALIVE_PROBE_COUNT
        user_timeout_ms = round((idle + interval * count) * 1000)
        return {
            "idle": idle,
            "interval": interval,
            "count": count,
            "user_timeout_ms": user_timeout_ms,
        }

    def _configure_tcp_keepalive(self, ws: Any) -> None:
        """Apply OS-level TCP keepalive to the WebSocket's underlying socket
        (issue #43 item 3), bounding how long a dead peer can go unnoticed.

        ``ws`` is whatever ``ws_factory`` returned -- normally a real
        ``websocket.WebSocket`` exposing ``.sock`` once connected, but the
        test harness's ``ScriptedWebSocket`` has no socket at all, and a
        future ``ws_factory`` might not either. Both are expected, not
        exceptional: this degrades silently (logged, never raised) rather
        than assume a real socket exists.

        Option names are platform-specific (macOS spells the idle-time knob
        ``TCP_KEEPALIVE``; Linux spells it ``TCP_KEEPIDLE`` and additionally
        has ``TCP_USER_TIMEOUT``), so every option is probed with
        ``getattr(socket, name, None)`` and silently skipped -- logged at
        WARNING -- when the platform lacks it. What *was* applied is logged
        at INFO.
        """
        sock = getattr(ws, "sock", None)
        if sock is None:
            logger.info(
                "WebSocket object has no 'sock' attribute -- skipping TCP keepalive "
                "tuning (expected for the test harness and any non-socket ws_factory)"
            )
            return

        if not self.ws_timeout:
            logger.warning(
                "No ws_timeout configured -- cannot derive TCP keepalive timings from "
                "the watchdog window, leaving OS defaults in place"
            )
            return

        timings = self._tcp_keepalive_timings(self.ws_timeout)

        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        except (OSError, AttributeError) as exc:
            logger.warning("Failed to enable SO_KEEPALIVE: %s", exc)
            return

        applied: list[str] = ["SO_KEEPALIVE=1"]
        for opt_name, value in (
            ("TCP_KEEPIDLE", timings["idle"]),
            ("TCP_KEEPALIVE", timings["idle"]),  # macOS's spelling of the same knob
            ("TCP_KEEPINTVL", timings["interval"]),
            ("TCP_KEEPCNT", timings["count"]),
            ("TCP_USER_TIMEOUT", timings["user_timeout_ms"]),
        ):
            opt = getattr(socket, opt_name, None)
            if opt is None:
                logger.warning(
                    "socket.%s is not available on this platform -- skipping", opt_name
                )
                continue
            try:
                sock.setsockopt(socket.IPPROTO_TCP, opt, value)
            except (OSError, AttributeError) as exc:
                logger.warning("Failed to set socket.%s=%s: %s", opt_name, value, exc)
                continue
            applied.append(f"{opt_name}={value}")

        logger.info(
            "TCP keepalive configured from ws_timeout=%.1fs: %s",
            self.ws_timeout,
            ", ".join(applied),
        )

    def _monitor(self, ws: Any, prompt_id: str) -> float | None:
        """Drain WS messages until our ``prompt_id`` reports completion.

        Returns the ``clock()`` reading taken when our ``execution_start``
        was observed (the render timer), or ``None`` if it never arrived.
        Messages belonging to another client's job (multi-tenancy -- ComfyUI
        broadcasts to every connected client) are silently ignored, including
        a foreign ``executing`` message with ``node is None``: only *our*
        ``prompt_id`` reporting ``node is None`` ends the loop.
        """
        render_start: float | None = None
        while True:
            try:
                raw = ws.recv()
            except WebSocketTimeoutException as exc:
                logger.error("WebSocket timed out monitoring prompt_id=%s: %s", prompt_id, exc)
                raise WebSocketTimeoutError(
                    f"WebSocket timed out monitoring prompt_id={prompt_id}"
                ) from exc
            except WebSocketConnectionClosedException as exc:
                logger.error(
                    "WebSocket disconnected while monitoring prompt_id=%s: %s", prompt_id, exc
                )
                raise WebSocketDisconnectedError(
                    f"WebSocket disconnected monitoring prompt_id={prompt_id}: {exc}"
                ) from exc

            if isinstance(raw, (bytes, bytearray)):
                logger.debug(
                    "Ignoring binary WS frame (%d bytes) for prompt_id=%s", len(raw), prompt_id
                )
                continue

            try:
                message = json.loads(raw)
            except (TypeError, ValueError):
                logger.debug("Ignoring non-JSON WS frame for prompt_id=%s: %r", prompt_id, raw)
                continue

            if not isinstance(message, dict):
                logger.debug("Ignoring non-object WS message for prompt_id=%s", prompt_id)
                continue

            msg_type = message.get("type")
            data = message.get("data") or {}

            if msg_type == "status":
                queue_remaining = (
                    data.get("status", {}).get("exec_info", {}).get("queue_remaining")
                )
                logger.info(
                    "ComfyUI queue status for prompt_id=%s: remaining=%s",
                    prompt_id,
                    queue_remaining,
                )
                continue

            msg_prompt_id = data.get("prompt_id")
            if msg_prompt_id is not None and msg_prompt_id != prompt_id:
                logger.debug(
                    "Ignoring WS message type=%s for foreign prompt_id=%s (ours=%s)",
                    msg_type,
                    msg_prompt_id,
                    prompt_id,
                )
                continue

            if msg_type == "execution_start":
                render_start = self.clock()
                logger.info("Execution started for prompt_id=%s", prompt_id)
            elif msg_type == "executing":
                node = data.get("node")
                if node is None:
                    if msg_prompt_id != prompt_id:
                        # Completion is the one signal we require an *explicit*
                        # id match for. An id-less executing/None frame on a
                        # multi-tenant server would otherwise end our loop early
                        # and send us to /history before our render exists.
                        logger.debug(
                            "Ignoring completion-shaped WS message with prompt_id=%r (ours=%s)",
                            msg_prompt_id,
                            prompt_id,
                        )
                        continue
                    logger.info("Execution completed for prompt_id=%s", prompt_id)
                    return render_start
                logger.info("Executing node=%s for prompt_id=%s", node, prompt_id)
            elif msg_type == "progress":
                logger.info(
                    "Progress prompt_id=%s node=%s %s/%s",
                    prompt_id,
                    data.get("node"),
                    data.get("value"),
                    data.get("max"),
                )
            elif msg_type == "execution_cached":
                logger.info(
                    "Nodes served from cache for prompt_id=%s: %s", prompt_id, data.get("nodes")
                )
            elif msg_type == "execution_error":
                node_id = data.get("node_id")
                node_type = data.get("node_type")
                exception_type = data.get("exception_type")
                exception_message = data.get("exception_message")
                logger.error(
                    "ComfyUI execution_error prompt_id=%s node_id=%s node_type=%s "
                    "exception_type=%s message=%s",
                    prompt_id,
                    node_id,
                    node_type,
                    exception_type,
                    exception_message,
                )
                raise WorkflowExecutionError(
                    f"ComfyUI execution failed at node {node_id} ({node_type}): "
                    f"{exception_type}: {exception_message}",
                    node_id=node_id,
                    node_type=node_type,
                    exception_type=exception_type,
                    exception_message=exception_message,
                )
            else:
                logger.debug(
                    "Ignoring unrecognized WS message type=%s for prompt_id=%s",
                    msg_type,
                    prompt_id,
                )

    def _close_ws(self, ws: Any, prompt_id: str) -> None:
        try:
            ws.close()
        except Exception as exc:  # noqa: BLE001 -- close must never mask the real error
            logger.warning("Error closing WebSocket for prompt_id=%s: %s", prompt_id, exc)

    # -- output retrieval ------------------------------------------------------- #

    def _fetch_history_video(self, prompt_id: str) -> dict[str, Any]:
        url = f"{self.base_url}/history/{prompt_id}"
        try:
            response = self.session.get(url, timeout=self.http_timeout)
        except requests.RequestException as exc:
            logger.error("GET %s failed: %s", url, exc)
            raise HistoryError(f"GET /history/{prompt_id} request failed: {exc}") from exc

        if response.status_code != 200:
            logger.error("GET %s returned status=%s", url, response.status_code)
            raise HistoryError(
                f"GET /history/{prompt_id} returned status {response.status_code}"
            )

        try:
            payload = response.json()
        except ValueError as exc:
            logger.error("GET %s returned a non-JSON body", url)
            raise HistoryError(f"GET /history/{prompt_id} returned a non-JSON response") from exc

        entry = payload.get(prompt_id)
        if not entry:
            logger.error("GET %s: no history entry present for prompt_id=%s", url, prompt_id)
            raise HistoryError(f"No history entry found for prompt_id={prompt_id}")

        outputs = entry.get("outputs") or {}
        video_meta = _find_video_output(outputs)
        if video_meta is None:
            logger.error(
                "GET %s: no video output found among outputs for prompt_id=%s (node_ids=%s)",
                url,
                prompt_id,
                list(outputs),
            )
            raise HistoryError(f"No video output found in history for prompt_id={prompt_id}")

        return video_meta

    def _fetch_view_bytes(self, prompt_id: str, video_meta: dict[str, Any]) -> bytes:
        params = {
            "filename": video_meta.get("filename", ""),
            "subfolder": video_meta.get("subfolder", ""),
            "type": video_meta.get("type", "output"),
        }
        url = f"{self.base_url}/view"
        try:
            response = self.session.get(url, params=params, timeout=self.http_timeout)
        except requests.RequestException as exc:
            logger.error(
                "GET %s failed for prompt_id=%s params=%s: %s", url, prompt_id, params, exc
            )
            raise OutputRetrievalError(f"GET /view request failed: {exc}") from exc

        if response.status_code != 200:
            logger.error(
                "GET %s returned status=%s for prompt_id=%s params=%s",
                url,
                response.status_code,
                prompt_id,
                params,
            )
            raise OutputRetrievalError(
                f"GET /view returned status {response.status_code} for {params}"
            )

        content = response.content
        if not content:
            logger.error(
                "GET %s returned zero bytes for prompt_id=%s params=%s", url, prompt_id, params
            )
            raise OutputRetrievalError(f"GET /view returned an empty body for {params}")

        return content

    def _write_video(self, output_dir: Path, chunk_id: int, content: bytes) -> Path:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        video_path = output_dir / f"chunk_{chunk_id:04d}.mp4"
        try:
            video_path.write_bytes(content)
        except OSError as exc:
            logger.error(
                "Failed to write video for chunk_id=%d to %s: %s", chunk_id, video_path, exc
            )
            raise OutputRetrievalError(f"Failed to write video file {video_path}: {exc}") from exc
        return video_path


def _job_carries(job: object, token: str, source: str) -> bool:
    """Whether a server job ``[number, prompt_id, graph, extra_data, ...]`` is
    the token's: by its id, or by ``extra_data["job_token"]``. A job that
    cannot be read raises, because skipping it could hide the one sought."""
    if not isinstance(job, list) or len(job) < 2 or not isinstance(job[1], str):
        raise JobLookupError(f"{source}: a job is not the expected list")
    extra_data = job[3] if len(job) > 3 else None
    return job[1] == token or (
        isinstance(extra_data, dict) and extra_data.get("job_token") == token
    )


def _find_video_output(outputs: dict[str, Any]) -> dict[str, Any] | None:
    """Scan every output collection on every node for an entry that looks like
    a video: a ``.mp4`` filename, or a ``format`` field mentioning ``video``.

    Deliberately does **not** key on a fixed collection name (e.g.
    ``"videos"``) -- real ComfyUI SaveVideo-style nodes have been inconsistent
    about it, and the harness's default is just a convention, not a contract.

    An item typed anything but ``"output"`` is skipped (#119): a ``LoadVideo``
    node lists the file it *loaded* in ``/history`` with ``type = "input"``, so
    a graph with a reference video otherwise hands back its own input clip as
    the render. An untyped item still counts, as it always has.
    """
    for node_outputs in outputs.values():
        if not isinstance(node_outputs, dict):
            continue
        for items in node_outputs.values():
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                if item.get("type", "output") != "output":
                    continue
                filename = str(item.get("filename", ""))
                fmt = str(item.get("format", ""))
                if filename.lower().endswith(_VIDEO_EXTENSION) or "video" in fmt.lower():
                    return item
    return None


__all__ = [
    "HISTORY_LOOKUP_ITEMS",
    "ComfyUIExecutionClient",
    "ExecutionError",
    "HistoryError",
    "JobLookupError",
    "JobSighting",
    "JobTokenInUseError",
    "OutputRetrievalError",
    "PromptSubmissionError",
    "SubmissionUnresolvedError",
    "WebSocketDisconnectedError",
    "WebSocketMonitoringError",
    "WebSocketTimeoutError",
    "WorkflowExecutionError",
    "valid_job_token",
]
