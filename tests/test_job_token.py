"""The job's token: a job that can be found without the reply to its submission.

Offline, against the fake ComfyUI and the scripted WebSocket.
"""

from __future__ import annotations

import itertools
import logging
from pathlib import Path

import pytest
import requests

from music_video_maker import execution
from music_video_maker.execution import (
    ComfyUIExecutionClient,
    ExecutionError,
    JobLookupError,
    JobSighting,
    JobTokenInUseError,
    PromptSubmissionError,
    SubmissionUnresolvedError,
    WorkflowExecutionError,
    valid_job_token,
)
from tests.harness.comfyui_mock import FakeComfyUISession, FakeResponse
from tests.harness.ws import ScriptedWebSocket, build_success_sequence

WORKFLOW = {"1": {"class_type": "UNETLoader", "inputs": {}}}
CLIENT_ID = "11111111-1111-4111-8111-111111111111"
TOKEN = "3f2b8c1e-9d4a-4e6b-8a7c-0123456789ab"
OTHER = "77777777-2222-4333-8444-555555555555"
CARRIES = {"job_token": TOKEN}

BAD_TOKENS = [
    TOKEN.upper(),
    TOKEN.replace("-", ""),
    "zzzzzzzz-9d4a-4e6b-8a7c-0123456789ab",
    TOKEN + "\n",
    12345,
    "",
]


class Sockets:
    """A ws_factory that remembers every socket it opened."""

    def __init__(self, messages=()):
        self.messages = list(messages)
        self.opened: list[ScriptedWebSocket] = []

    def __call__(self, url, **kwargs):
        ws = ScriptedWebSocket(self.messages)
        ws.connect(url, **kwargs)
        self.opened.append(ws)
        return ws


def make_client(session, sockets=None):
    return ComfyUIExecutionClient(
        base_url=session.base_url,
        session=session,
        ws_factory=sockets if sockets is not None else Sockets(),
        client_id=CLIENT_ID,
        clock=itertools.count(0.0, 1.0).__next__,
    )


def posts(session):
    return [r for r in session.requests if r.method == "POST"]


def prompt_posts(session):
    return [r for r in posts(session) if r.url.endswith("/prompt")]


def calls(session):
    return [(r.method, r.url.removeprefix(session.base_url)) for r in session.requests]


def gets_after_the_post(session):
    methods = [r.method for r in session.requests]
    return methods[methods.index("POST") + 1 :].count("GET")


def rendering_session(**kwargs):
    """Every accepted job gets its history entry *as it is accepted*: a token
    must not name anything on the server before the call."""
    session = FakeComfyUISession(**kwargs)
    session.enable_auto_history(video_bytes=b"the take")
    return session


class AfterThePost(FakeComfyUISession):
    """Does something to the server once a submission has reached it."""

    def __init__(self, then, **kwargs):
        super().__init__(**kwargs)
        self.then = then

    def post(self, url, **kwargs):
        try:
            return super().post(url, **kwargs)
        finally:
            if url.endswith("/prompt"):
                self.then(self)


# -- the token's form -------------------------------------------------------- #


def test_valid_job_token_takes_a_canonical_uuid():
    assert valid_job_token(TOKEN)


@pytest.mark.parametrize("bad", BAD_TOKENS + [None])
def test_valid_job_token_refuses_everything_else(bad):
    assert not valid_job_token(bad)


def test_the_new_errors_are_execution_errors():
    assert issubclass(SubmissionUnresolvedError, ExecutionError)
    assert issubclass(JobLookupError, ExecutionError)
    assert not issubclass(SubmissionUnresolvedError, PromptSubmissionError)


# -- T-1 to T-4: the token travels with the job ------------------------------ #


def test_t1_no_token_posts_exactly_prompt_and_client_id(tmp_path: Path):
    session = FakeComfyUISession()
    session.seed_history_success("prompt-0001", video_filename="a.mp4")
    client = make_client(session, Sockets(build_success_sequence("prompt-0001")))

    client.execute(WORKFLOW, chunk_id=1, output_dir=tmp_path)

    (post,) = prompt_posts(session)
    assert post.kwargs["json"] == {"prompt": WORKFLOW, "client_id": CLIENT_ID}


def test_t2_a_token_is_the_jobs_id_and_travels_in_extra_data(tmp_path: Path, caplog):
    session = rendering_session()
    client = make_client(session, Sockets(build_success_sequence(TOKEN)))

    with caplog.at_level(logging.WARNING, logger=execution.__name__):
        result = client.execute(WORKFLOW, chunk_id=1, output_dir=tmp_path, job_token=TOKEN)

    (post,) = prompt_posts(session)
    assert post.kwargs["json"] == {
        "prompt": WORKFLOW,
        "client_id": CLIENT_ID,
        "prompt_id": TOKEN,
        "extra_data": {"job_token": TOKEN},
    }
    assert result.prompt_id == TOKEN
    assert result.errors == ()
    assert [r for r in caplog.records if r.levelno == logging.WARNING] == []


@pytest.mark.parametrize("bad", BAD_TOKENS)
def test_t3_a_malformed_token_is_refused_before_anything_is_opened(tmp_path: Path, bad):
    session = FakeComfyUISession()
    sockets = Sockets()
    client = make_client(session, sockets)

    with pytest.raises(ValueError):
        client.execute(WORKFLOW, chunk_id=1, output_dir=tmp_path, job_token=bad)

    assert session.requests == []
    assert sockets.opened == []


def test_t4_a_server_that_ignores_the_id(tmp_path: Path, caplog):
    session = FakeComfyUISession(ignores_prompt_id=True)
    session.seed_history_success("prompt-0001", video_filename="a.mp4")
    client = make_client(session, Sockets(build_success_sequence("prompt-0001")))

    with caplog.at_level(logging.WARNING, logger=execution.__name__):
        result = client.execute(WORKFLOW, chunk_id=1, output_dir=tmp_path, job_token=TOKEN)

    assert result.prompt_id == "prompt-0001"
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert TOKEN in warnings[0].getMessage()
    assert client.find_job(TOKEN) == JobSighting(TOKEN, "finished", ("prompt-0001",))


# -- T-5 to T-8: find_job ---------------------------------------------------- #


def _pending(session):
    session.add_job(TOKEN, extra_data=CARRIES, state="pending")


def _running(session):
    session.add_job(TOKEN, extra_data=CARRIES, state="running")


def _finished(session):
    session.seed_history_success(TOKEN, video_filename="a.mp4")


def _failed(session):
    session.seed_history_failure(TOKEN)


@pytest.mark.parametrize(
    "arrange, state, ids",
    [
        (_pending, "queued", (TOKEN,)),
        (_running, "running", (TOKEN,)),
        (_finished, "finished", (TOKEN,)),
        (_failed, "failed", (TOKEN,)),
        (lambda session: None, "not found", ()),
    ],
    ids=["pending", "running", "finished", "failed", "never-sent"],
)
def test_t5_find_job(arrange, state, ids):
    session = FakeComfyUISession()
    arrange(session)
    # Someone else's jobs are on the server too.
    session.add_job(OTHER, extra_data={"job_token": OTHER}, state="running")
    session.seed_history_success("prompt-9", video_filename="z.mp4")

    assert make_client(session).find_job(TOKEN) == JobSighting(TOKEN, state, ids)


@pytest.mark.parametrize("state, word", [("pending", "queued"), ("running", "running")])
def test_find_job_matches_extra_data_in_the_queue(state, word):
    session = FakeComfyUISession()
    session.add_job("prompt-0007", extra_data=CARRIES, state=state)

    assert make_client(session).find_job(TOKEN) == JobSighting(TOKEN, word, ("prompt-0007",))


def test_find_job_reads_a_job_whose_extra_data_is_not_an_object():
    session = FakeComfyUISession()
    session.override_get(
        "/queue",
        FakeResponse(
            200,
            json_data={"queue_running": [[1, TOKEN, {}, None, []]], "queue_pending": []},
        ),
    )

    assert make_client(session).find_job(TOKEN).state == "running"


def test_find_job_lists_the_history_only_when_the_token_is_no_id():
    session = FakeComfyUISession()
    _finished(session)
    client = make_client(session)

    client.find_job(TOKEN)
    assert not any(r.url.endswith("/history") for r in session.requests)

    client.find_job(OTHER)
    (listing,) = [r for r in session.requests if r.url.endswith("/history")]
    assert listing.kwargs["params"] == {"max_items": 64}


def test_t6_two_jobs_carrying_one_token_are_both_reported():
    session = FakeComfyUISession()
    session.add_job("prompt-0002", extra_data=CARRIES, state="pending")
    session.add_job(TOKEN, extra_data=CARRIES, state="running")

    assert make_client(session).find_job(TOKEN) == JobSighting(
        TOKEN, "running", (TOKEN, "prompt-0002")
    )


def test_ids_are_listed_running_then_queued_then_history_each_once():
    session = FakeComfyUISession()
    session.add_job("old", extra_data=CARRIES)
    session.seed_history_failure("old")
    session.add_job("waiting", extra_data=CARRIES, state="pending")
    session.add_job("going", extra_data=CARRIES, state="running")
    session.add_job("going", extra_data=CARRIES, state="pending")

    assert make_client(session).find_job(TOKEN).prompt_ids == ("going", "waiting", "old")


def test_one_id_listed_twice_in_the_queue_is_warned_about(caplog):
    session = FakeComfyUISession()
    _running(session)
    _pending(session)

    with caplog.at_level(logging.WARNING, logger=execution.__name__):
        sighting = make_client(session).find_job(TOKEN)

    assert sighting.prompt_ids == (TOKEN,)
    assert any("more than once" in r.getMessage() for r in caplog.records)


def test_a_success_that_is_not_completed_is_not_finished():
    session = FakeComfyUISession()
    status = {"status_str": "success", "completed": False}
    entry = {"prompt": [1, TOKEN, {}, {}, []], "status": status}
    session.override_get(f"/history/{TOKEN}", FakeResponse(200, json_data={TOKEN: entry}))

    assert make_client(session).find_job(TOKEN).state == "failed"


UNREADABLE = {
    "500": FakeResponse(500, json_data={"error": "boom"}),
    "not-json": FakeResponse(200, content=b"<html>"),
    "a-list": FakeResponse(200, json_data=[1, 2]),
    "network": requests.ConnectionError("down"),
}


@pytest.mark.parametrize("path", ["/queue", f"/history/{TOKEN}", "/history"])
@pytest.mark.parametrize("reply", UNREADABLE.values(), ids=UNREADABLE.keys())
def test_t7_a_failed_lookup_is_never_not_found(path, reply):
    session = FakeComfyUISession()
    session.override_get(path, reply)

    with pytest.raises(JobLookupError):
        make_client(session).find_job(TOKEN)


@pytest.mark.parametrize(
    "path, body",
    [
        ("/queue", {}),
        ("/queue", {"queue_running": []}),
        ("/queue", {"queue_running": {}, "queue_pending": []}),
        ("/queue", {"queue_running": ["a job"], "queue_pending": []}),
        ("/queue", {"queue_running": [[1]], "queue_pending": []}),
        ("/history", {"p": "an entry"}),
        ("/history", {"p": {"outputs": {}}}),
        (f"/history/{TOKEN}", {TOKEN: {"prompt": [1, TOKEN, {}, {}, []], "status": None}}),
    ],
)
def test_t7_a_body_of_another_shape_is_a_failed_lookup(path, body):
    session = FakeComfyUISession()
    session.override_get(path, FakeResponse(200, json_data=body))

    with pytest.raises(JobLookupError):
        make_client(session).find_job(TOKEN)


def test_t8_find_job_sends_only_gets():
    session = FakeComfyUISession()
    sockets = Sockets()
    make_client(session, sockets).find_job(TOKEN)

    assert {r.method for r in session.requests} == {"GET"}
    assert sockets.opened == []


def test_find_job_refuses_a_malformed_token_without_asking():
    session = FakeComfyUISession()

    with pytest.raises(ValueError):
        make_client(session).find_job("../queue")

    assert session.requests == []


# -- T-9 to T-16: a lost reply ----------------------------------------------- #


@pytest.mark.parametrize("state", ["pending", "running"])
def test_t9_lost_reply_job_still_on_the_server_is_monitored(tmp_path: Path, state):
    session = rendering_session()
    session.lose_next_reply(state=state)
    sockets = Sockets(build_success_sequence(TOKEN))

    result = make_client(session, sockets).execute(
        WORKFLOW, chunk_id=3, output_dir=tmp_path, job_token=TOKEN
    )

    assert len(prompt_posts(session)) == 1
    assert result.prompt_id == TOKEN
    assert result.video_file.read_bytes() == b"the take"
    assert result.render_seconds is not None  # it was witnessed
    assert len(sockets.opened) == 1
    assert sockets.opened[0].close_calls == 1


def test_t9_lost_reply_on_a_server_with_its_own_ids(tmp_path: Path):
    session = FakeComfyUISession(ignores_prompt_id=True)
    session.seed_history_success("prompt-0001", video_filename="a.mp4")
    session.lose_next_reply(state="running")
    client = make_client(session, Sockets(build_success_sequence("prompt-0001")))

    result = client.execute(WORKFLOW, chunk_id=3, output_dir=tmp_path, job_token=TOKEN)

    assert result.prompt_id == "prompt-0001"
    assert len(prompt_posts(session)) == 1


def test_t10_lost_reply_job_already_finished(tmp_path: Path):
    session = rendering_session()
    session.lose_next_reply(state=None)
    sockets = Sockets()  # recv() would raise: it must not be read

    result = make_client(session, sockets).execute(
        WORKFLOW, chunk_id=3, output_dir=tmp_path, job_token=TOKEN
    )

    assert len(prompt_posts(session)) == 1
    assert result.prompt_id == TOKEN
    assert result.video_file.read_bytes() == b"the take"
    assert result.render_seconds is None
    assert len(result.errors) == 1
    assert "lost" in result.errors[0] and "finished" in result.errors[0]
    assert sockets.opened[0].close_calls == 1


def test_lost_reply_job_failed(tmp_path: Path):
    session = FakeComfyUISession()
    session.lose_next_reply(state="failed")
    sockets = Sockets()

    with pytest.raises(WorkflowExecutionError) as caught:
        make_client(session, sockets).execute(
            WORKFLOW, chunk_id=3, output_dir=tmp_path, job_token=TOKEN
        )

    assert TOKEN in str(caught.value)
    assert len(prompt_posts(session)) == 1
    assert sockets.opened[0].close_calls == 1


def _unresolved(session, tmp_path):
    sockets = Sockets()
    with pytest.raises(SubmissionUnresolvedError) as caught:
        make_client(session, sockets).execute(
            WORKFLOW, chunk_id=3, output_dir=tmp_path, job_token=TOKEN
        )
    assert len(prompt_posts(session)) == 1
    assert len(posts(session)) == 1  # no interrupt, no free: the job may be running
    assert sockets.opened[0].close_calls == 1
    message = str(caught.value)
    assert TOKEN in message
    assert "nothing was sent again" in message.lower()
    return message


def test_t11_lost_reply_job_nowhere(tmp_path: Path):
    session = FakeComfyUISession()
    session.lose_next_reply(accepted=False)

    assert "not found" in _unresolved(session, tmp_path)


def test_t12_lost_reply_lookup_fails(tmp_path: Path):
    session = AfterThePost(
        lambda s: s.override_get("/queue", requests.ConnectionError("still down"))
    )
    session.lose_next_reply(state="pending")

    assert "still down" in _unresolved(session, tmp_path)


def test_lost_reply_lookup_breaks_in_an_unforeseen_way(tmp_path: Path):
    session = AfterThePost(lambda s: s.override_get("/queue", RuntimeError("something else")))
    session.lose_next_reply(state="pending")

    assert "something else" in _unresolved(session, tmp_path)


@pytest.mark.parametrize("state", ["running", None])
def test_t13_lost_reply_two_jobs_carry_the_token(tmp_path: Path, state):
    session = AfterThePost(lambda s: s.add_job("prompt-9", extra_data=CARRIES, state="pending"))
    if state is None:
        session.enable_auto_history()
    session.lose_next_reply(state=state)

    message = _unresolved(session, tmp_path)
    assert "prompt-9" in message


@pytest.mark.parametrize("how", ["network", "not_json", "no_fields"])
def test_t14_lost_reply_without_a_token_is_as_today(tmp_path: Path, how):
    session = FakeComfyUISession()
    session.lose_next_reply(how=how, state="pending")
    sockets = Sockets()

    with pytest.raises(PromptSubmissionError) as caught:
        make_client(session, sockets).execute(WORKFLOW, chunk_id=3, output_dir=tmp_path)

    assert type(caught.value) is PromptSubmissionError
    assert [r for r in session.requests if r.method == "GET"] == []
    assert sockets.opened[0].close_calls == 1


@pytest.mark.parametrize(
    "arrange",
    [
        lambda s: s.queue_refusal("invalid_prompt_id"),
        lambda s: s.queue_node_errors({"7": {"errors": [{"message": "missing"}]}}, status=400),
    ],
    ids=["invalid_prompt_id", "node_errors"],
)
def test_t15_a_refusal_is_a_refusal_and_nothing_is_looked_up(tmp_path: Path, arrange):
    session = FakeComfyUISession()
    arrange(session)
    sockets = Sockets()

    with pytest.raises(PromptSubmissionError) as caught:
        make_client(session, sockets).execute(
            WORKFLOW, chunk_id=3, output_dir=tmp_path, job_token=TOKEN
        )

    assert type(caught.value) is PromptSubmissionError
    assert gets_after_the_post(session) == 0
    assert sockets.opened[0].close_calls == 1


@pytest.mark.parametrize("how", ["not_json", "no_fields"])
def test_t16_an_unreadable_reply_is_handled_as_a_lost_one(tmp_path: Path, how):
    session = rendering_session()
    session.lose_next_reply(how=how, state="pending")
    client = make_client(session, Sockets(build_success_sequence(TOKEN)))

    result = client.execute(WORKFLOW, chunk_id=3, output_dir=tmp_path, job_token=TOKEN)

    assert result.prompt_id == TOKEN
    assert len(prompt_posts(session)) == 1


def test_an_error_that_is_not_the_servers_object_is_no_refusal(tmp_path: Path):
    """A proxy's ``{"error": "..."}`` says nothing about whether the job queued."""

    class Proxy(FakeComfyUISession):
        def post(self, url, **kwargs):
            self._record("POST", url, kwargs)
            return FakeResponse(504, json_data={"error": "gateway timeout"})

    message = _unresolved(Proxy(), tmp_path)

    assert "neither an acceptance nor a refusal" in message


# -- a token names one sending ----------------------------------------------- #


@pytest.mark.parametrize(
    "arrange, state",
    [(_pending, "queued"), (_running, "running"), (_finished, "finished"), (_failed, "failed")],
    ids=["queued", "running", "finished", "failed"],
)
def test_a_token_already_in_use_is_not_sent_again(tmp_path: Path, arrange, state):
    session = FakeComfyUISession()
    arrange(session)
    sockets = Sockets()

    with pytest.raises(JobTokenInUseError) as caught:
        make_client(session, sockets).execute(
            WORKFLOW, chunk_id=3, output_dir=tmp_path, job_token=TOKEN
        )

    assert isinstance(caught.value, PromptSubmissionError)
    assert TOKEN in str(caught.value) and state in str(caught.value)
    assert posts(session) == []
    assert sockets.opened == []


def test_an_old_take_is_never_returned_as_a_new_one(tmp_path: Path):
    """A token with a finished job, sent again, the submission lost on the way."""
    session = FakeComfyUISession()
    session.seed_history_success(TOKEN, video_filename="old.mp4", video_bytes=b"OLD TAKE")
    session.lose_next_reply(accepted=False)

    with pytest.raises(JobTokenInUseError):
        make_client(session).execute(WORKFLOW, chunk_id=0, output_dir=tmp_path, job_token=TOKEN)

    assert list(tmp_path.iterdir()) == []


def test_the_second_of_two_calls_with_one_token_sends_nothing(tmp_path: Path):
    session = rendering_session()
    client = make_client(session, Sockets(build_success_sequence(TOKEN)))
    client.execute(WORKFLOW, chunk_id=0, output_dir=tmp_path, job_token=TOKEN)

    with pytest.raises(JobTokenInUseError):
        client.execute(WORKFLOW, chunk_id=0, output_dir=tmp_path, job_token=TOKEN)

    assert len(prompt_posts(session)) == 1


def test_a_lookup_that_fails_before_the_post_sends_nothing(tmp_path: Path):
    session = FakeComfyUISession()
    session.override_get("/queue", requests.ConnectionError("down"))
    sockets = Sockets()

    with pytest.raises(JobLookupError):
        make_client(session, sockets).execute(
            WORKFLOW, chunk_id=3, output_dir=tmp_path, job_token=TOKEN
        )

    assert posts(session) == []
    assert sockets.opened == []


def test_the_requests_of_a_call_with_and_without_a_token(tmp_path: Path):
    session = rendering_session()
    make_client(session, Sockets(build_success_sequence("prompt-0001"))).execute(
        WORKFLOW, chunk_id=1, output_dir=tmp_path
    )
    assert calls(session) == [
        ("POST", "/prompt"),
        ("GET", "/history/prompt-0001"),
        ("GET", "/view"),
    ]

    session = rendering_session()
    make_client(session, Sockets(build_success_sequence(TOKEN))).execute(
        WORKFLOW, chunk_id=1, output_dir=tmp_path, job_token=TOKEN
    )
    assert calls(session) == [
        ("GET", "/queue"),
        ("GET", f"/history/{TOKEN}"),
        ("GET", "/history"),
        ("POST", "/prompt"),
        ("GET", f"/history/{TOKEN}"),
        ("GET", "/view"),
    ]


# -- with a token, only a reply that says so is a refusal -------------------- #

_ERRORS = {"9": {"errors": [{"message": "bad"}]}}
_TYPED = {"type": "prompt_outputs_failed_validation", "message": "no"}

NEITHER = {
    "502-proxy-error-object": (502, {"error": {"code": 502, "message": "bad gateway"}}),
    "502-typed-error": (502, {"error": _TYPED}),
    "200-typed-error": (200, {"error": _TYPED}),
    "200-node-errors-no-id": (200, {"prompt_id": None, "node_errors": _ERRORS}),
    "200-numeric-id": (200, {"prompt_id": 123, "node_errors": {}}),
    "500-with-an-id": (500, {"prompt_id": "zzz"}),
    "400-with-an-id": (400, {"prompt_id": "zzz", "node_errors": _ERRORS}),
    "400-untyped-error": (400, {"error": {"message": "no"}}),
    "400-numeric-type": (400, {"error": {"type": 4}}),
    "400-string-error": (400, {"error": "no"}),
}


@pytest.mark.parametrize("status, body", NEITHER.values(), ids=NEITHER.keys())
def test_any_other_reply_is_a_lost_one(tmp_path: Path, status, body):
    session = rendering_session()
    session.lose_next_reply(how=FakeResponse(status, json_data=body), state="pending")
    client = make_client(session, Sockets(build_success_sequence(TOKEN)))

    result = client.execute(WORKFLOW, chunk_id=3, output_dir=tmp_path, job_token=TOKEN)

    assert result.prompt_id == TOKEN
    assert len(prompt_posts(session)) == 1
    assert gets_after_the_post(session) > 1  # the lookup, then the output


@pytest.mark.parametrize(
    "body",
    [{"error": _TYPED}, {"node_errors": _ERRORS}, {"prompt_id": None, "node_errors": _ERRORS}],
    ids=["typed-error", "node-errors", "null-id"],
)
def test_a_400_that_says_so_is_a_refusal(tmp_path: Path, body):
    session = FakeComfyUISession()
    session.lose_next_reply(how=FakeResponse(400, json_data=body), accepted=False)

    with pytest.raises(PromptSubmissionError) as caught:
        make_client(session).execute(WORKFLOW, chunk_id=3, output_dir=tmp_path, job_token=TOKEN)

    assert type(caught.value) is PromptSubmissionError
    assert caught.value.node_errors == body.get("node_errors", {})
    assert gets_after_the_post(session) == 0


def test_an_acceptance_that_carries_node_errors_is_monitored(tmp_path: Path, caplog):
    session = rendering_session()
    session.queue_partial_node_errors(_ERRORS)
    client = make_client(session, Sockets(build_success_sequence(TOKEN)))

    with caplog.at_level(logging.WARNING, logger=execution.__name__):
        result = client.execute(WORKFLOW, chunk_id=3, output_dir=tmp_path, job_token=TOKEN)

    assert result.video_file.read_bytes() == b"the take"
    (warning,) = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert "bad" in warning.getMessage()


def test_without_a_token_node_errors_are_still_a_refusal(tmp_path: Path):
    session = rendering_session()
    session.queue_partial_node_errors(_ERRORS)

    with pytest.raises(PromptSubmissionError) as caught:
        make_client(session).execute(WORKFLOW, chunk_id=3, output_dir=tmp_path)

    assert caught.value.node_errors == _ERRORS


# -- what the docstrings owe a driver ---------------------------------------- #


def _doc(function) -> str:
    return " ".join(function.__doc__.split())


def test_execute_says_what_to_do_after_an_error():
    doc = _doc(ComfyUIExecutionClient.execute)
    assert "After any error from a call that had a token, look the token up" in doc
    assert "before sending anything" in doc


def test_find_job_says_one_id_can_be_two_jobs():
    doc = _doc(ComfyUIExecutionClient.find_job)
    assert "may show as one id unless both are in the queue" in doc
    assert "refuses a token in use" in doc
