"""``python -m music_video_maker.joblookup``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import requests

from music_video_maker import joblookup
from tests.harness.comfyui_mock import FakeComfyUISession

TOKEN = "3f2b8c1e-9d4a-4e6b-8a7c-0123456789ab"


def run(session, token=TOKEN):
    return joblookup.main([token, "--comfyui", session.base_url], session=session)


def test_t17_found(capsys):
    session = FakeComfyUISession()
    session.add_job(TOKEN, extra_data={"job_token": TOKEN}, state="pending")

    assert run(session) == 0

    out = capsys.readouterr().out
    assert out.count("\n") == 1
    assert json.loads(out) == {"token": TOKEN, "state": "queued", "prompt_ids": [TOKEN]}
    assert {r.method for r in session.requests} == {"GET"}


def test_t17_found_failed_is_still_found(capsys):
    session = FakeComfyUISession()
    session.seed_history_failure(TOKEN)

    assert run(session) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "failed"


def test_t17_not_found(capsys):
    assert run(FakeComfyUISession()) == 1

    out = capsys.readouterr().out
    assert out.count("\n") == 1
    assert json.loads(out) == {"token": TOKEN, "state": "not found", "prompt_ids": []}


def test_t17_lookup_fails(capsys):
    session = FakeComfyUISession()
    session.override_get("/queue", requests.ConnectionError("down"))

    assert run(session) == 2

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "down" in captured.err


def test_t17_malformed_token(capsys):
    session = FakeComfyUISession()

    assert run(session, TOKEN.upper()) == 2

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "UUID" in captured.err
    assert session.requests == []


def test_help_says_what_not_found_means(capsys):
    with pytest.raises(SystemExit) as caught:
        joblookup.main(["--help"])

    assert caught.value.code == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "not found" in text
    assert "does not mean" in text


@pytest.mark.parametrize("name", ["test_job_token.py", "test_joblookup.py"])
def test_no_citation_of_an_uncommitted_file(name):
    """``build/`` is in ``.gitignore``, so nothing committed may point into it."""
    ignored = "docs/" + "build"

    assert ignored not in (Path(__file__).parent / name).read_text()
