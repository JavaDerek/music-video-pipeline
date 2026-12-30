"""The spoken renderer driven by another program: state, compile, gate, stop.

General form: a renderer that another program drives must be able to say what it is about to send
before it sends it, name the job before the server does, and be stopped at the last step.
Everything runs offline: fakes for the client, the stager, ffmpeg and the gate program.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import subprocess
import sys
import wave
from fractions import Fraction
from pathlib import Path

import pytest

from music_video_maker import contracts, execution
from music_video_maker import spokenrender as sr
from music_video_maker import spokenscript as ss
from music_video_maker.provenance import sha256_file
from music_video_maker.workflow_graph import find_one_node, resolve_chunk_seed
from tests import test_spokenrender
from tests.harness.comfyui_mock import FakeComfyUISession
from tests.test_spokenrender import (
    SCRIPT,
    TEMPLATE,
    FakeClient,
    FakeStager,
    ScriptedScorer,
    _row,
    fake_check,
    fake_runner,
    template,
    write_wav,
)
from tests.test_spokenscript import GOOD

project = test_spokenrender.project   # the fixture

TOKEN_A = "11111111-2222-3333-4444-555555555555"
TOKEN_B = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
SILENT = "Wordless passage: the character stays silent throughout this shot."
FRAMED = "framed head and shoulders, the face taking up most of the frame."


class TokenClient(FakeClient):
    """A client that takes ``job_token``, and records exactly which keywords each call had."""

    def __init__(self, unresolved_on: str | None = None) -> None:
        super().__init__()
        self.kwargs: list[dict] = []
        self.unresolved_on = unresolved_on

    def execute(self, workflow, chunk_id, output_dir, **kwargs):
        self.kwargs.append(kwargs)
        if self.unresolved_on and _prefix(workflow) == f"spoken_{self.unresolved_on}":
            self.workflows.append(workflow)
            raise execution.SubmissionUnresolvedError("the reply was lost and the job not found")
        return super().execute(workflow, chunk_id, output_dir)


def faithful_runner(args):
    """Like ffmpeg in the one respect that matters here: its output depends on its input and on
    the length it was asked for."""
    args = list(args)
    if "-t" not in args:
        return fake_runner(args)
    source = Path(args[args.index("-i") + 1])
    seconds = args[args.index("-t") + 1]
    body = source.read_bytes() if source.is_file() else b""
    Path(args[-1]).write_bytes(seconds.encode() + b":" + body)
    return subprocess.CompletedProcess(args, 0, b"", b"")


def _prefix(workflow):
    return find_one_node(workflow, "SaveVideo")[1]["inputs"]["filename_prefix"]


def _seed_of(workflow):
    return find_one_node(workflow, "RandomNoise")[1]["inputs"]["noise_seed"]


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load(project: Path, only=None):
    script = ss.load_script(project / "script.toml")
    return script, sr.plan_shots(script, project / "lines", only=only)


def _render(project: Path, client, *, only=None, stager=None, out="out", seed=11, width=864,
            height=480, runner=faithful_runner, **kw):
    script, plans = _load(project, only)
    return sr.render_shots(script, plans, template=template(), client=client,
                           stager=stager or FakeStager(), out_dir=project / out, seed=seed,
                           width=width, height=height, runner=runner, check=fake_check, **kw)


def _compile(project: Path, *, only=None, out="compiled", seed=11, width=864, height=480,
             plans_edit=None, **kw):
    script, plans = _load(project, only)
    if plans_edit:
        plans = plans_edit(plans)
    return sr.compile_shots(script, plans, template=template(), out_dir=project / out, seed=seed,
                            width=width, height=height, runner=faithful_runner, **kw)


def _records(project: Path, out: str = "out") -> dict[str, dict]:
    prov = json.loads((project / out / "provenance.json").read_text())
    return {s["shot_id"]: s for s in prov["shots"]}


def _request(project: Path, shot_id: str, out: str = "out") -> dict:
    return json.loads((project / out / "requests" / f"{shot_id}.json").read_text())


def _edit(project: Path, old: str, new: str) -> None:
    path = project / "script.toml"
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new, 1))


def _jobs(project: Path, shots) -> Path:
    path = project / "jobs.json"
    path.write_text(shots if isinstance(shots, str) else json.dumps({"shots": shots}))
    return path


def _auth(project: Path) -> str:
    auth = project / "auth.pdf"
    auth.write_bytes(b"x")
    return str(auth)


def _cli(project: Path, *extra: str) -> int:
    return sr.main([str(project / "script.toml"), "--lines", str(project / "lines"),
                    "--out", str(project / "out"), "--h3-authorization", _auth(project),
                    "--template", str(TEMPLATE), "--comfyui", "http://127.0.0.1:9", *extra])


@dataclasses.dataclass
class Comfy:
    client: TokenClient
    stagers: list
    gate_calls: list


def _fake_comfy(monkeypatch, client=None, gate_exits=()) -> Comfy:
    """``main`` with every outside thing replaced. ``gate_exits`` is one (returncode, output)
    per gate call, in order; past the end, the gate accepts."""
    from music_video_maker import custody, staging

    comfy = Comfy(client or TokenClient(), [], [])
    exits = list(gate_exits)

    class Stager(FakeStager):
        session = None

        def __init__(self, url):
            super().__init__()
            comfy.stagers.append(self)

    def gate_runner(args, timeout=None):
        comfy.gate_calls.append(list(args))
        code, out = exits.pop(0) if exits else (0, b"")
        return subprocess.CompletedProcess(args, code, out, b"")

    monkeypatch.setattr(staging, "ComfyUIAssetStager", Stager)
    monkeypatch.setattr(execution, "ComfyUIExecutionClient", lambda url: comfy.client)
    monkeypatch.setattr(custody, "preflight_free_vram", lambda *a, **k: None)
    monkeypatch.setattr(sr, "_default_runner", faithful_runner)
    monkeypatch.setattr(sr, "_default_gate_runner", gate_runner)
    monkeypatch.setattr(sr.setupmatch, "check_shot", fake_check)
    # assemble_cut / reuse_takes bind check_shot as a default argument
    monkeypatch.setattr(sr.reuse_takes, "__kwdefaults__",
                        {**sr.reuse_takes.__kwdefaults__, "check": fake_check})
    monkeypatch.setattr(sr.assemble_cut, "__kwdefaults__",
                        {**sr.assemble_cut.__kwdefaults__, "check": fake_check})
    monkeypatch.setattr(sr.render_shots, "__kwdefaults__",
                        {**sr.render_shots.__kwdefaults__, "check": fake_check})
    return comfy


FOUR = """
[cast.ada]
name = "Ada"
appearance = "tall woman"
voice = "clear"
portrait = "cast/ada.png"

[cast.bo]
name = "Bo"
appearance = "old man"
voice = "deep"
portrait = "cast/bo.png"

[setup.crowd]
characters = ["mara", "teo", "ada", "bo"]
posture = { mara = "seated", teo = "standing", ada = "standing", bo = "seated" }
still = "stills/crowd.png"
framing = "medium"

[[shot]]
id = "s4"
seconds = 3
characters = ["mara", "teo", "ada", "bo"]
speaker = "mara"
line = "All of you."
text = "The four of them around a fire."
posture = { mara = "seated", teo = "standing", ada = "standing", bo = "seated" }
setup = "crowd"
[shot.delivery]
pace = "normal"
pitch = "low"
volume = "normal"
"""


def _add_crowd(project: Path, people: int = 4) -> None:
    block = FOUR
    if people == 3:
        block = (block.replace(', "bo"]', "]").replace(', bo = "seated"', "")
                 .split("[cast.bo]")[0] + "[setup.crowd]" + block.split("[setup.crowd]")[1]
                 .replace(', "bo"]', "]").replace(', bo = "seated"', ""))
    with (project / "script.toml").open("a") as f:
        f.write(block)
    for rel in ("cast/ada.png", "cast/bo.png", "stills/crowd.png"):
        (project / rel).write_bytes(b"png:" + rel.encode())
    write_wav(project / "lines" / "s4.wav", 1.0)


# --------------------------------------------------------------------------- R-1 nothing changes


def _old_compose(script, shot) -> str:
    """``compose_generation_prompt`` as it was before it was built from parts."""
    parts = [script.style.strip()] if script.style.strip() else []
    if shot.characters and shot.line is None:
        from music_video_maker.prompting import wordless_clause

        parts.append(wordless_clause(len(shot.characters)) + ".")
    for who in shot.characters:
        member = script.cast.get(who)
        if member is None:
            continue
        posture = shot.posture.get(who, "")
        bits = [member.name]
        if posture:
            bits.append(posture)
        sentence = ", ".join(bits)
        if member.garment:
            sentence += f", in {member.garment}"
        if member.appearance:
            sentence += f", {member.appearance}"
        parts.append(sentence + ".")
    if shot.text.strip():
        parts.append(shot.text.strip())
    return " ".join(parts)


def _old_shot_prompt(script, shot) -> str:
    from music_video_maker.prompting import _framing_clause

    prompt = _old_compose(script, shot)
    setup = script.setups.get(shot.setup) if shot.setup else None
    if setup is not None and setup.framing:
        who = (shot.speaker,) if shot.speaker else setup.characters
        clause = _framing_clause(tuple(script.cast[k] for k in who if k in script.cast),
                                 setup.framing)
        if clause:
            prompt = prompt.rstrip()
            prompt += ("" if prompt.endswith(".") else ".") + f" {clause}."
    return prompt + sr.SPEAKER_TAG if shot.line else prompt


def _empty_shot_text() -> str:
    from tests.test_spokenrender import EMPTY_SHOT

    return EMPTY_SHOT


@pytest.mark.parametrize("text", [SCRIPT, GOOD, SCRIPT + _empty_shot_text(), SCRIPT + FOUR],
                         ids=["render", "lint", "empty", "four"])
def test_r1_the_prompts_are_byte_for_byte_what_they_were(text):
    script = ss.load_script_text(text)
    assert script.shots
    for shot in script.shots:
        assert ss.compose_generation_prompt(script, shot) == _old_compose(script, shot)
        assert sr.shot_prompt(script, shot) == _old_shot_prompt(script, shot)
        parts = sr.shot_prompt_parts(script, shot)
        assert "".join(t for _, t in parts) == _old_shot_prompt(script, shot)


def test_r1_a_render_with_nothing_new_submits_and_records_what_it_did(project):
    client, stager = TokenClient(), FakeStager()
    _render(project, client, stager=stager, runner=fake_runner)
    script, plans = _load(project)
    expected = []
    for plan in plans:
        who = plan.shot.characters[0]
        setup = plan.shot.setup
        expected.append(sr.build_shot_workflow(
            template(), prompt=_old_shot_prompt(script, plan.shot), width=864, height=480,
            frames=plan.frames, seed=resolve_chunk_seed(11, plan.index),
            images=[f"up_{who}.png"],
            line=f"up_{plan.shot.id}_pad.wav" if plan.line else None,
            still=f"up_{setup}.png", prefix=f"spoken_{plan.shot.id}"))
    assert client.workflows == expected
    assert client.kwargs == [{}, {}, {}]
    assert stager.uploads == ["mara.png", "mara_single.png", "s1_pad.wav", "teo.png",
                              "teo_single.png", "teo.png", "teo_single.png", "s3_pad.wav"]
    s1 = _records(project)["s1"]
    assert (project / "out" / "takes" / "s1.mp4").read_bytes() == b"mp4:spoken_s1"
    assert s1["inputs"] == {
        "reference_image": _sha(project / "cast" / "mara.png"),
        "setup_still": _sha(project / "stills" / "mara_single.png"),
        "reference_audio": hashlib.sha256(b"ffmpeg").hexdigest()}
    before = {"backend": "local_h3", "tier": "draft", "resolution": "864x480", "frames": 124,
              "fps": 24, "duration_seconds": 124 / 24, "task_id": "pid-0", "cost_usd": None,
              "output_file": str(project / "out" / "takes" / "s1.mp4"),
              "output_sha256": sha256_file(project / "out" / "takes" / "s1.mp4"),
              "model": find_one_node(template(), "UNETLoader")[1]["inputs"]["unet_name"]}
    assert {k: s1[k] for k in before} == before
    notes = s1["notes"]
    assert (notes["setup"], notes["setupmatch_distance"], notes["seed"]) == (
        "mara_single", 4.2, resolve_chunk_seed(11, 0))


# --------------------------------------------------------------------------- R1: --jobs


def test_r2_a_stated_seed_is_used_and_the_rest_are_derived(project):
    client = TokenClient()
    _render(project, client, stated={"s2": sr.ShotJob(seed=4242)})
    assert [_seed_of(w) for w in client.workflows] == [
        resolve_chunk_seed(11, 0), 4242, resolve_chunk_seed(11, 2)]
    records = _records(project)
    assert records["s2"]["notes"]["seed"] == 4242
    assert records["s2"]["notes"]["seed_stated"] is True
    assert records["s1"]["notes"]["seed_stated"] is False
    assert _request(project, "s2")["seed"] == 4242
    assert _request(project, "s2")["seed_stated"] is True


def test_r2_the_seed_written_down_is_read_back_from_the_graph(project, monkeypatch):
    real = sr.build_shot_workflow

    def other_seed(*args, **kwargs):
        kwargs["seed"] = 999
        return real(*args, **kwargs)

    monkeypatch.setattr(sr, "build_shot_workflow", other_seed)
    _render(project, TokenClient(), only={"s1"}, stated={"s1": sr.ShotJob(seed=4242)})
    assert _records(project)["s1"]["notes"]["seed"] == 999
    assert _request(project, "s1")["seed"] == 999


def test_r3_inserting_a_shot_moves_derived_seeds_and_not_stated_ones(project):
    stated = {"s2": sr.ShotJob(seed=4242)}
    before = TokenClient()
    _render(project, before, stated=stated)
    _edit(project, '[[shot]]\nid = "s1"',
          '[[shot]]\nid = "s0"\nseconds = 3\ncharacters = ["teo"]\ntext = "Teo waits."\n'
          'posture = { teo = "standing" }\nsetup = "teo_single"\n\n[[shot]]\nid = "s1"')
    after = TokenClient()
    _render(project, after, stated=stated, out="again")
    old = {_prefix(w): _seed_of(w) for w in before.workflows}
    new = {_prefix(w): _seed_of(w) for w in after.workflows}
    assert new["spoken_s2"] == old["spoken_s2"] == 4242
    assert new["spoken_s1"] == old["spoken_s1"] + 1
    assert new["spoken_s3"] == old["spoken_s3"] + 1


def test_load_jobs_reads_seeds_and_tokens(project):
    path = _jobs(project, {"s1": {"seed": 0, "token": TOKEN_A}, "s2": {"seed": 2**32 - 1},
                           "s3": {}})
    script = ss.load_script(project / "script.toml")
    assert sr.load_jobs(path, script) == {
        "s1": sr.ShotJob(0, TOKEN_A), "s2": sr.ShotJob(2**32 - 1, None), "s3": sr.ShotJob()}


BAD_JOBS = {
    "not_json": ("{nope", "JSON"),
    "a_list": ("[]", "shots"),
    "extra_top_key": ('{"shots": {}, "other": 1}', "other"),
    "shots_not_object": ('{"shots": []}', "shots"),
    "entry_not_object": ({"s1": 5}, "s1"),
    "unknown_shot": ({"zz": {"seed": 1}}, "zz"),
    "unknown_key": ({"s1": {"sed": 1}}, "sed"),
    "negative_seed": ({"s1": {"seed": -1}}, "seed"),
    "seed_too_big": ({"s1": {"seed": 2**32}}, "seed"),
    "float_seed": ({"s1": {"seed": 1.5}}, "seed"),
    "bool_seed": ({"s1": {"seed": True}}, "seed"),
    "null_seed": ({"s1": {"seed": None}}, "seed"),
    "upper_token": ({"s1": {"token": TOKEN_B.upper()}}, "token"),
    "shared_token": ({"s1": {"token": TOKEN_A}, "s2": {"token": TOKEN_A}}, "s2"),
    "repeated_shot": ('{"shots": {"s1": {"seed": 1}, "s1": {"seed": 2}}}', "twice"),
}


@pytest.mark.parametrize("content,named", BAD_JOBS.values(), ids=BAD_JOBS)
def test_r4_a_bad_jobs_file_is_refused_before_anything_is_uploaded(project, capsys, monkeypatch,
                                                                   content, named):
    comfy = _fake_comfy(monkeypatch)
    assert _cli(project, "--jobs", str(_jobs(project, content))) == 2
    assert named in capsys.readouterr().err
    assert comfy.stagers == [] and comfy.client.workflows == []


def test_r4_every_fault_is_named(project, capsys, monkeypatch):
    _fake_comfy(monkeypatch)
    jobs = _jobs(project, {"zz": {}, "s1": {"seed": -1, "token": "no"}})
    assert _cli(project, "--jobs", str(jobs)) == 2
    err = capsys.readouterr().err
    assert "zz" in err and "seed" in err and "token" in err


def test_r4_a_jobs_file_that_is_not_there_is_refused(project, capsys, monkeypatch):
    _fake_comfy(monkeypatch)
    assert _cli(project, "--jobs", str(project / "none.json")) == 2
    assert "none.json" in capsys.readouterr().err


@pytest.mark.parametrize("key,value", [("seed", 7), ("token", TOKEN_A)])
def test_r4_retakes_are_refused_for_a_stated_seed_or_token(project, capsys, monkeypatch, key,
                                                           value):
    comfy = _fake_comfy(monkeypatch)
    jobs = _jobs(project, {"s1": {key: value}})
    assert _cli(project, "--jobs", str(jobs), "--sync", str(project), "--retakes", "1") == 2
    err = capsys.readouterr().err
    assert "--retakes" in err and "s1" in err and key in err
    assert comfy.stagers == []
    with pytest.raises(sr.SpokenRenderError, match=key):
        _render(project, comfy.client, retakes=1,
                stated={"s1": sr.ShotJob(**{key: value})})
    assert comfy.client.workflows == []


def test_r5_a_token_reaches_execute_for_its_shot_and_no_other(project):
    client = TokenClient()
    _render(project, client, stated={"s2": sr.ShotJob(token=TOKEN_A)})
    assert client.kwargs == [{}, {"job_token": TOKEN_A}, {}]
    records = _records(project)
    assert records["s2"]["notes"]["job_token"] == TOKEN_A
    assert "job_token" not in records["s1"]["notes"]
    assert _request(project, "s2")["token"] == TOKEN_A
    assert _request(project, "s1")["token"] is None


def test_r5_the_command_passes_the_jobs_file_through(project, monkeypatch):
    comfy = _fake_comfy(monkeypatch)
    assert _cli(project, "--jobs", str(_jobs(project, {"s1": {"seed": 5, "token": TOKEN_A}}))) == 0
    assert comfy.client.kwargs[0] == {"job_token": TOKEN_A}
    assert _seed_of(comfy.client.workflows[0]) == 5


# --------------------------------------------------------------------------- R2: the request


def test_r6_every_upload_is_recorded_in_order(project):
    _add_crowd(project, people=3)
    client = TokenClient()
    _render(project, client, only={"s4"})
    uploads = _request(project, "s4")["uploads"]
    roles = ["reference_image_1", "reference_image_2", "reference_image_3", "setup_still",
             "reference_audio"]
    files = [project / "cast" / "mara.png", project / "cast" / "teo.png",
             project / "cast" / "ada.png", project / "stills" / "crowd.png",
             project / "out" / "lines" / "s4_pad.wav"]
    assert [u["role"] for u in uploads] == roles
    for upload, path in zip(uploads, files, strict=True):
        assert upload["path"] == str(path)
        assert upload["sha256"] == _sha(path)
        assert upload["size"] == path.stat().st_size
        assert upload["name"] == f"up_{path.name}"
    record = _records(project)["s4"]
    assert record["inputs"] == {
        "reference_image": _sha(files[0]), "reference_image_2": _sha(files[1]),
        "reference_image_3": _sha(files[2]), "setup_still": _sha(files[3]),
        "reference_audio": _sha(files[4])}
    assert record["notes"]["uploads"] == [
        {"role": u["role"], "sha256": u["sha256"], "name": u["name"]} for u in uploads]
    assert record["notes"]["request_digest"] == _request(project, "s4")["digest"]


def test_the_request_holds_every_field_and_the_posted_graph(project):
    client = TokenClient()
    _render(project, client, only={"s1"})
    request = _request(project, "s1")
    assert set(request) == {
        "shot_id", "index", "prompt", "prompt_parts", "width", "height", "frames", "seed",
        "seed_stated", "token", "anchored", "uploads", "audio", "workflow", "digest",
        "digest_without_seed", "renderer"}
    assert request["workflow"] == client.workflows[0]
    assert request["renderer"] == {"module": "music_video_maker.spokenrender", "version": "0.1.0"}
    assert (request["shot_id"], request["index"], request["anchored"]) == ("s1", 0, True)
    assert (request["width"], request["height"], request["frames"]) == (864, 480, 124)


def test_two_files_under_one_server_name_are_refused(project):
    class Same(FakeStager):
        def upload_image(self, path):
            return "same.png"

    client = TokenClient()
    with pytest.raises(sr.SpokenRenderError, match="same.png"):
        _render(project, client, only={"s1"}, stager=Same())
    assert client.workflows == []


def test_a_file_changed_between_two_shots_is_recorded_as_what_was_uploaded(project):
    """The stager uploads a path once; a later shot refers to those first bytes."""
    portrait = project / "cast" / "teo.png"
    first = _sha(portrait)

    class Editing(TokenClient):
        def execute(self, workflow, chunk_id, output_dir, **kwargs):
            portrait.write_bytes(b"changed")
            return super().execute(workflow, chunk_id, output_dir, **kwargs)

    _render(project, Editing(), only={"s2", "s3"})
    assert _records(project)["s3"]["inputs"]["reference_image"] == first


def _sources(parts, needle):
    return [s for s, t in parts if needle in t]


def test_r7_prompt_parts_say_whose_words_are_whose(project):
    with (project / "script.toml").open("a") as f:
        f.write(_empty_shot_text())
    script = ss.load_script(project / "script.toml")
    shots = {s.id: s for s in script.shots}
    speaking = sr.shot_prompt_parts(script, shots["s1"])
    assert "".join(t for _, t in speaking) == sr.shot_prompt(script, shots["s1"])
    assert {s for s, _ in speaking} == {"script", "renderer"}
    assert speaking[-1] == ("renderer", sr.SPEAKER_TAG)
    assert speaking[-2] == ("renderer", f" Mara is {FRAMED}")
    for text in ("Late afternoon, a dry hillside.", "Mara", "seated",
                 "weathered woman in her forties",
                 "Medium close-up of Mara seated, raising a hand."):
        assert ("script", text) in speaking
    silent = sr.shot_prompt_parts(script, shots["s2"])
    assert "".join(t for _, t in silent) == sr.shot_prompt(script, shots["s2"])
    assert ("renderer", SILENT) in silent
    assert ("renderer", f" Teo is {FRAMED}") in silent
    assert not _sources(silent, "<Picture 1>")
    parts = sr.shot_prompt_parts(script, shots["s4"])            # nobody in it
    assert "".join(t for _, t in parts) == sr.shot_prompt(script, shots["s4"])
    assert ("script", "The empty hillside at dusk, grass moving.") in parts
    assert not _sources(parts, "Wordless") and not _sources(parts, "<Picture 1>")


def test_r7_separators_and_supplied_stops_are_the_renderers(project):
    _edit(project, "Teo, patient.", "Teo, patient")
    script = ss.load_script(project / "script.toml")
    parts = sr.shot_prompt_parts(script, script.shots[2])
    at = parts.index(("script", "Medium close-up of Teo, patient"))
    assert parts[at - 1] == ("renderer", " ") and parts[at + 1] == ("renderer", ".")
    assert ("renderer", ", ") in parts


def test_r8_a_replaced_speaker_tag_is_honoured(project, monkeypatch):
    monkeypatch.setattr(sr, "SPEAKER_TAG", " The first picture talks.")
    (compiled,) = _compile(project, only={"s1"})
    assert compiled.prompt.endswith(" The first picture talks.")
    assert compiled.prompt_parts[-1] == ("renderer", " The first picture talks.")
    assert "<Picture 1>" not in compiled.prompt


def _exact_line(path: Path, frames: int, rate: int = 24000) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * (frames * rate // 24))


def test_r9_audio_says_how_a_line_became_a_shot(project):
    _exact_line(project / "lines" / "s1.wav", 124)
    seen: list[list[str]] = []

    def runner(args):
        seen.append(list(args))
        return faithful_runner(args)

    (compiled, silent) = _compile(project, only={"s1", "s2"})
    assert compiled.frames == 141                         # the default 0.5 s tail
    assert compiled.audio["tail_seconds"] == 0.5
    assert compiled.audio["source_seconds"] == str(Fraction(124, 24))
    assert compiled.audio["frames_seconds"] == str(Fraction(141, 24))
    assert silent.audio is None

    _edit(project, "[script]\n", "[script]\ntail_seconds = 0\n")
    script, plans = _load(project, only={"s1"})
    (exact,) = sr.compile_shots(script, plans, template=template(), out_dir=project / "c2",
                                seed=11, width=864, height=480, runner=runner)
    assert exact.frames == 124
    assert exact.audio["source_seconds"] == exact.audio["frames_seconds"] == "31/6"
    assert exact.audio["tail_seconds"] == 0.0
    assert exact.audio["source_sha256"] == _sha(project / "lines" / "s1.wav")
    pad = seen[-1]
    assert pad[pad.index("-t") + 1] == f"{exact.audio['padded_seconds']:.6f}"


# --------------------------------------------------------------------------- R3: --compile-only


def test_r10_a_compile_sends_nothing(project, capsys, monkeypatch):
    from music_video_maker import staging

    real_stager = staging.ComfyUIAssetStager
    mock = FakeComfyUISession(base_url="http://127.0.0.1:9")
    sockets: list[str] = []

    def client(url):
        return real_client(url, session=mock, ws_factory=lambda u: sockets.append(u))

    real_client = execution.ComfyUIExecutionClient
    monkeypatch.setattr(staging, "ComfyUIAssetStager",
                        lambda url: real_stager(url, session=mock))
    monkeypatch.setattr(execution, "ComfyUIExecutionClient", client)
    monkeypatch.setattr(sr, "_default_runner", faithful_runner)
    assert _cli(project, "--compile-only") == 0
    out = capsys.readouterr().out
    for sid in ("s1", "s2", "s3"):
        path = project / "out" / "requests" / f"{sid}.json"
        assert f"compiled: {path}" in out
        request = json.loads(path.read_text())
        for upload in request["uploads"]:
            assert upload["name"] == f"sha256:{upload['sha256']}"
    assert mock.requests == [] and sockets == []
    assert not (project / "out" / "takes").exists()
    assert not (project / "out" / "spoken_cut.mp4").exists()
    assert not (project / "out" / "provenance.json").exists()


def test_r10_compile_only_takes_only_jobs_and_the_size(project, capsys, monkeypatch):
    comfy = _fake_comfy(monkeypatch)
    (project / "lines" / "s3.wav").unlink()          # not needed: s3 is not compiled
    jobs = _jobs(project, {"s1": {"seed": 77, "token": TOKEN_A}})
    assert _cli(project, "--compile-only", "--only", "s1", "--jobs", str(jobs), "--no-anchor",
                "--width", "640", "--height", "360") == 0
    request = _request(project, "s1")
    assert (request["seed"], request["token"], request["anchored"]) == (77, TOKEN_A, False)
    assert (request["width"], request["height"]) == (640, 360)
    assert not (project / "out" / "requests" / "s2.json").exists()
    assert comfy.stagers == []


def test_compile_only_refuses_a_missing_line(project, capsys, monkeypatch):
    _fake_comfy(monkeypatch)
    (project / "lines" / "s3.wav").unlink()
    assert _cli(project, "--compile-only") == 2
    assert "s3" in capsys.readouterr().err
    assert not (project / "out" / "requests").exists()


def test_compile_only_refuses_when_the_padding_fails(project, capsys, monkeypatch):
    _fake_comfy(monkeypatch)
    monkeypatch.setattr(sr, "_default_runner",
                        lambda a: subprocess.CompletedProcess(a, 1, b"", b"no such codec"))
    assert _cli(project, "--compile-only") == 2
    assert "no such codec" in capsys.readouterr().err


@pytest.mark.parametrize("extra", [("--assemble-only",), ("--sync", "."), ("--gate", "true")])
def test_r19_compile_only_does_not_combine(project, capsys, monkeypatch, extra):
    comfy = _fake_comfy(monkeypatch)
    try:
        code = _cli(project, "--compile-only", *extra)
    except SystemExit as exc:                      # argparse's own refusal
        code = exc.code
    assert code == 2
    assert "--compile-only" in capsys.readouterr().err
    assert comfy.stagers == []


def _digests(project: Path, **kw) -> dict[str, str]:
    return {c.shot_id: c.digest() for c in _compile(project, **kw)}


def test_r11_a_compile_and_the_last_step_of_a_render_have_one_digest(project, monkeypatch):
    comfy = _fake_comfy(monkeypatch)
    assert _cli(project, "--compile-only") == 0
    compiled = {s: _request(project, s) for s in ("s1", "s2", "s3")}
    assert _cli(project, "--gate", "check-it") == 0
    for sid, before in compiled.items():
        sent = _request(project, sid)
        assert sent["digest"] == before["digest"]
        assert sent["uploads"] != before["uploads"]          # the server's names differ
        assert _records(project)[sid]["notes"]["request_digest"] == before["digest"]
    assert len(comfy.client.workflows) == 3


def test_the_digest_is_the_canonical_json_the_brief_states(project):
    (c,) = _compile(project, only={"s1"})
    names = {u.name: f"sha256:{u.sha256}" for u in c.uploads}
    graph = copy.deepcopy(c.workflow)
    for node in graph.values():
        node["inputs"] = {k: names.get(v, v) if isinstance(v, str) else v
                          for k, v in node["inputs"].items()}
    body = {"prompt": c.prompt, "width": 864, "height": 480, "frames": 124, "seed": c.seed,
            "anchored": True, "uploads": [[u.role, u.sha256] for u in c.uploads],
            "workflow": graph}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert c.digest() == hashlib.sha256(text.encode("utf-8")).hexdigest()


def _word(project):
    _edit(project, "raising a hand", "raising a palm")
    return {}


def _swap_portraits(project):
    _edit(project, 'characters = ["mara", "teo", "ada", "bo"]\nspeaker',
          'characters = ["mara", "ada", "teo", "bo"]\nspeaker')
    return {}


def _fourth_picture(project):
    (project / "cast" / "bo.png").write_bytes(b"png:someone else")
    return {}


def _line_bytes(project):
    with wave.open(str(project / "lines" / "s1.wav"), "rb") as r:
        params, frames = r.getparams(), r.readframes(r.getnframes())
    with wave.open(str(project / "lines" / "s1.wav"), "wb") as w:
        w.setparams(params)
        w.writeframes(b"\x01\x00" + frames[2:])
    return {}


def _more_frames(project):
    return {"plans_edit": lambda plans: [dataclasses.replace(p, frames=141) for p in plans]}


CHANGES = {
    "a_word": ("s1", _word),
    "portraits_swapped": ("s4", _swap_portraits),
    "fourth_picture": ("s4", _fourth_picture),
    "line_bytes": ("s1", _line_bytes),
    "seed": ("s1", lambda p: {"seed": 12}),
    "frames": ("s1", _more_frames),
    "size": ("s1", lambda p: {"width": 640, "height": 360}),
    "anchored": ("s1", lambda p: {"anchor": False}),
}


@pytest.mark.parametrize("shot,change", CHANGES.values(), ids=CHANGES)
def test_r12_any_change_changes_the_digest(project, shot, change):
    _add_crowd(project)
    before = _digests(project, only={shot})[shot]
    kw = change(project)
    assert _digests(project, only={shot}, **kw)[shot] != before


def test_r13_server_names_and_the_token_do_not_change_the_digest(project):
    class Renamed(FakeStager):
        def upload_image(self, path):
            return "other/" + super().upload_image(path)

        def upload_audio(self, path):
            return "other/" + super().upload_audio(path)

    _render(project, TokenClient(), out="a")
    _render(project, TokenClient(), out="b", stager=Renamed(),
            stated={"s1": sr.ShotJob(token=TOKEN_A)})
    _render(project, TokenClient(), out="c", stated={"s1": sr.ShotJob(token=TOKEN_B)})
    digests = {_request(project, "s1", out)["digest"] for out in "abc"}
    assert len(digests) == 1
    assert _request(project, "s1", "a")["workflow"] != _request(project, "s1", "b")["workflow"]


# --------------------------------------------------------------------------- R4: the gate


def test_r14_what_the_gate_saw_on_disk_is_what_is_submitted(project):
    client = TokenClient()
    seen: dict[str, dict] = {}

    def gate(compiled):
        seen[compiled.shot_id] = _request(project, compiled.shot_id)

    _render(project, client, gate=gate)
    assert [seen[s]["workflow"] for s in ("s1", "s2", "s3")] == client.workflows


def _refuse(shot_id):
    def gate(compiled):
        if compiled.shot_id == shot_id:
            raise sr.SubmissionRefused("not this one")
    return gate


def test_r15_a_refusal_stops_the_run_at_that_shot(project):
    client = TokenClient()
    with pytest.raises(sr.SubmissionRefused) as caught:
        _render(project, client, gate=_refuse("s2"))
    assert caught.value.shot_id == "s2"
    assert [_prefix(w) for w in client.workflows] == ["spoken_s1"]
    assert client.freed == 1
    assert list(_records(project)) == ["s1"]
    assert (project / "out" / "takes" / "s1.mp4").is_file()


def test_r15_the_command_exits_3_and_writes_no_cut(project, capsys, monkeypatch):
    comfy = _fake_comfy(monkeypatch, gate_exits=[(0, b""), (1, b"checking\nbad portrait\n\n")])
    assert _cli(project, "--gate", "verify --strict 'two words'") == 3
    assert "refused: s2: bad portrait" in capsys.readouterr().err
    assert len(comfy.client.workflows) == 1 and comfy.client.freed == 1
    assert comfy.gate_calls == [
        ["verify", "--strict", "two words", str(project / "out" / "requests" / f"{s}.json")]
        for s in ("s1", "s2")]
    assert not (project / "out" / "spoken_cut.mp4").exists()


def test_a_gate_that_prints_nothing_is_still_named(project, capsys, monkeypatch):
    _fake_comfy(monkeypatch, gate_exits=[(5, b"")])
    assert _cli(project, "--gate", "verify") == 3
    assert "refused: s1: verify exited 5" in capsys.readouterr().err


def test_r16_a_gate_program_that_does_not_exist_is_a_refusal(project, capsys, monkeypatch):
    real = sr._default_gate_runner
    comfy = _fake_comfy(monkeypatch)
    monkeypatch.setattr(sr, "_default_gate_runner", real)
    assert _cli(project, "--gate", str(project / "no-such-program")) == 3
    assert "refused: s1:" in capsys.readouterr().err
    assert comfy.client.workflows == [] and comfy.client.freed == 1


def test_a_real_gate_program_is_run_and_its_last_line_reported(project, capsys, monkeypatch):
    real = sr._default_gate_runner
    comfy = _fake_comfy(monkeypatch)
    monkeypatch.setattr(sr, "_default_gate_runner", real)
    program = project / "gate.py"
    program.write_text("import json, sys\nrequest = json.load(open(sys.argv[1]))\n"
                       "print('looked at', request['shot_id'], file=sys.stderr)\nsys.exit(1)\n")
    assert _cli(project, "--gate", f"'{sys.executable}' '{program}'") == 3
    assert "refused: s1: looked at s1" in capsys.readouterr().err
    assert comfy.client.workflows == []


@pytest.mark.parametrize("gate", ["", "   ", "open 'quote"])
def test_a_gate_that_cannot_be_split_is_refused_before_rendering(project, capsys, monkeypatch,
                                                                 gate):
    comfy = _fake_comfy(monkeypatch)
    assert _cli(project, "--gate", gate) == 2
    assert "--gate" in capsys.readouterr().err
    assert comfy.stagers == []


def test_r17_a_gate_cannot_change_what_is_submitted(project):
    client = TokenClient()

    def gate(compiled):
        compiled.to_dict()["workflow"].clear()
        compiled.workflow.clear()
        compiled.audio and compiled.audio.clear()

    _render(project, client, gate=gate)
    assert [_prefix(w) for w in client.workflows] == ["spoken_s1", "spoken_s2", "spoken_s3"]
    assert _request(project, "s1")["workflow"] == client.workflows[0]
    assert _request(project, "s1")["audio"]


def test_r18_the_gate_runs_after_this_shots_uploads_and_before_the_next(project):
    stager = FakeStager()
    seen: list[list[str]] = []
    _render(project, TokenClient(), stager=stager, gate=lambda c: seen.append(list(stager.uploads)))
    assert seen[0] == ["mara.png", "mara_single.png", "s1_pad.wav"]
    assert seen[1] == seen[0] + ["teo.png", "teo_single.png"]


# --------------------------------------------------------------------------- R5: unresolved


def test_r20_an_unresolved_submission_stops_the_run(project, capsys, monkeypatch):
    comfy = _fake_comfy(monkeypatch, client=TokenClient(unresolved_on="s2"))
    jobs = _jobs(project, {"s2": {"token": TOKEN_A}})
    assert _cli(project, "--jobs", str(jobs)) == 4
    err = capsys.readouterr().err
    assert f"unresolved: s2 (token {TOKEN_A}): the reply was lost" in err
    assert [_prefix(w) for w in comfy.client.workflows] == ["spoken_s1", "spoken_s2"]
    assert comfy.client.freed == 1
    assert _request(project, "s2")["token"] == TOKEN_A
    assert list(_records(project)) == ["s1"]
    assert not (project / "out" / "spoken_cut.mp4").exists()


# --------------------------------------------------------------------------- R-21 retakes


def test_r21_each_retake_has_its_own_request_digest(project, monkeypatch):
    written: list[dict] = []
    real = sr.record_shot

    def record(path, shot, **kw):
        written.append(dict(shot.notes))
        return real(path, shot, **kw)

    monkeypatch.setattr(sr, "record_shot", record)
    client = TokenClient()
    scorer = ScriptedScorer({0: [_row(0, 10, 7.5), _row(0, 4, 2.0), _row(0, 9, 7.1)]})
    _render(project, client, only={"s1"}, scorer=scorer, retakes=2)
    assert client.kwargs == [{}, {}, {}]
    attempts, kept = written[:3], written[3]
    assert len({n["request_digest"] for n in attempts}) == 3
    assert [n["seed"] for n in attempts] == [_seed_of(w) for w in client.workflows]
    assert kept["request_digest"] == attempts[1]["request_digest"]
    assert _request(project, "s1")["digest"] == attempts[2]["request_digest"]


# --------------------------------------------------------------------------- after the review


class Raising(TokenClient):
    """``execute`` raises ``error`` for one shot."""

    def __init__(self, shot_id: str, error: Exception) -> None:
        super().__init__()
        self.shot_id, self.error = shot_id, error

    def execute(self, workflow, chunk_id, output_dir, **kwargs):
        if _prefix(workflow) == f"spoken_{self.shot_id}":
            self.workflows.append(workflow)
            raise self.error
        return super().execute(workflow, chunk_id, output_dir, **kwargs)


def _sent_and_lost():
    return [execution.WebSocketDisconnectedError("socket lost"),
            execution.WebSocketTimeoutError("watchdog"),
            execution.HistoryError("no history"),
            execution.OutputRetrievalError("no output"),
            execution.SubmissionUnresolvedError("reply lost"),
            execution.WorkflowExecutionError("CUDA", node_id="1", node_type="x",
                                             exception_type="E", exception_message="m")]


@pytest.mark.parametrize("error", _sent_and_lost(), ids=lambda e: type(e).__name__)
def test_ruling7_a_sent_job_that_was_not_collected_exits_4(project, capsys, monkeypatch, error):
    comfy = _fake_comfy(monkeypatch, client=Raising("s2", error))
    assert _cli(project, "--jobs", str(_jobs(project, {"s2": {"token": TOKEN_A}}))) == 4
    assert f"unresolved: s2 (token {TOKEN_A}): {error}" in capsys.readouterr().err
    assert [_prefix(w) for w in comfy.client.workflows] == ["spoken_s1", "spoken_s2"]
    assert comfy.client.freed == 1
    assert not (project / "out" / "spoken_cut.mp4").exists()


@pytest.mark.parametrize("name", ["JobTokenInUseError", "JobLookupError"])
def test_ruling7_nothing_posted_is_a_refusal(project, capsys, monkeypatch, name):
    error = getattr(execution, name)("token state: finished")
    comfy = _fake_comfy(monkeypatch, client=Raising("s2", error))
    assert _cli(project, "--jobs", str(_jobs(project, {"s2": {"token": TOKEN_A}}))) == 3
    err = capsys.readouterr().err
    assert "refused: s2: token state: finished" in err and "unresolved" not in err
    assert len(comfy.client.workflows) == 2 and comfy.client.freed == 1


@pytest.mark.parametrize("token,error", [
    (None, execution.HistoryError("no history")),
    (TOKEN_A, execution.PromptSubmissionError("bad graph"))], ids=["no_token", "rejected"])
def test_ruling7_otherwise_the_error_is_as_it_was(project, monkeypatch, token, error):
    _fake_comfy(monkeypatch, client=Raising("s2", error))
    jobs = _jobs(project, {"s2": {"token": token} if token else {}})
    with pytest.raises(type(error)):
        _cli(project, "--jobs", str(jobs))


def test_ruling8_a_file_that_changes_during_its_upload_is_refused(project, capsys, monkeypatch):
    from music_video_maker import staging

    comfy = _fake_comfy(monkeypatch)
    portrait = project / "cast" / "teo.png"
    base = staging.ComfyUIAssetStager

    class Racy(base):
        def upload_image(self, path):
            name = super().upload_image(path)
            if Path(path).name == "teo.png":
                portrait.write_bytes(b"EDITED")
            return name

    monkeypatch.setattr(staging, "ComfyUIAssetStager", Racy)
    assert _cli(project) == 3
    err = capsys.readouterr().err
    assert "refused: s2:" in err and str(portrait) in err
    assert [_prefix(w) for w in comfy.client.workflows] == ["spoken_s1"]
    assert comfy.client.freed == 1


def test_ruling8_holds_for_a_compile(project, capsys, monkeypatch):
    _fake_comfy(monkeypatch)
    portrait = project / "cast" / "mara.png"
    real = sr._StandInStager.upload_image

    def upload(self, path):
        name = real(self, path)
        if Path(path).name == "mara.png":
            portrait.write_bytes(b"EDITED")
        return name

    monkeypatch.setattr(sr._StandInStager, "upload_image", upload)
    assert _cli(project, "--compile-only") == 3
    assert "refused: s1:" in capsys.readouterr().err


class NamedAs(FakeStager):
    """The server calls the portrait ``name``."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self.name = name

    def upload_image(self, path):
        given = super().upload_image(path)
        return self.name if Path(path).name == "mara.png" else given


def test_ruling9_a_name_that_is_also_a_setting_does_not_change_the_digest(project):
    (compiled,) = _compile(project, only={"s1"})
    _render(project, TokenClient(), only={"s1"}, stager=NamedAs("simple"))
    assert any("simple" in node["inputs"].values() for node in compiled.workflow.values())
    assert _request(project, "s1")["digest"] == compiled.digest()


def test_ruling9_two_settings_are_never_digested_alike(project):
    (c,) = _compile(project, only={"s1"})

    def named(name):
        graph = copy.deepcopy(c.workflow)
        for node in graph.values():
            if node["class_type"] == "LoadImage" and node["inputs"]["image"] == c.uploads[0].name:
                node["inputs"]["image"] = name
        find_one_node(graph, "BasicScheduler")[1]["inputs"]["scheduler"] = name
        uploads = (dataclasses.replace(c.uploads[0], name=name), *c.uploads[1:])
        return dataclasses.replace(c, workflow=graph, uploads=uploads).digest()

    assert named("simple") != named("normal")


def _script_gate(project: Path, body: str) -> str:
    program = project / "gate.py"
    program.write_text(body)
    return f"'{sys.executable}' '{program}'"


def _real_gate(monkeypatch):
    real = sr._default_gate_runner
    comfy = _fake_comfy(monkeypatch)
    monkeypatch.setattr(sr, "_default_gate_runner", real)
    return comfy


def test_ruling10_a_gate_that_does_not_answer_is_a_refusal(project, capsys, monkeypatch):
    comfy = _real_gate(monkeypatch)
    gate = _script_gate(project, "import time\ntime.sleep(60)\n")
    assert _cli(project, "--gate", gate, "--gate-timeout", "0.5") == 3
    err = capsys.readouterr().err
    assert "refused: s1:" in err and "0.5 s" in err
    assert comfy.client.workflows == [] and comfy.client.freed == 1


def test_ruling10_a_gates_own_children_cannot_hold_the_card(project, capsys, monkeypatch):
    comfy = _real_gate(monkeypatch)
    assert _cli(project, "--gate", "/bin/sh -c 'sleep 8; exit 0'", "--gate-timeout", "0.5") == 3
    assert comfy.client.workflows == []


def test_ruling10_the_gates_standard_input_is_closed_and_the_default_limit_is_120(
        project, monkeypatch):
    seen: dict = {}

    def fake_run(args, **kwargs):
        seen.update(kwargs)
        return subprocess.CompletedProcess(args, 1, b"no", None)

    _real_gate(monkeypatch)
    monkeypatch.setattr(sr.subprocess, "run", fake_run)
    assert _cli(project, "--gate", "check") == 3
    assert seen["stdin"] == subprocess.DEVNULL and seen["timeout"] == 120.0


@pytest.mark.parametrize("value", ["0", "-1", "inf", "nan"])
def test_ruling10_a_time_limit_must_be_a_positive_number(project, capsys, monkeypatch, value):
    comfy = _fake_comfy(monkeypatch)
    assert _cli(project, "--gate", "check", "--gate-timeout", value) == 2
    assert "--gate-timeout" in capsys.readouterr().err
    assert comfy.stagers == []


def test_ruling11_what_the_client_noted_is_kept(project):
    class Noting(TokenClient):
        def execute(self, workflow, chunk_id, output_dir, **kwargs):
            result = super().execute(workflow, chunk_id, output_dir, **kwargs)
            if chunk_id == 0:
                return contracts.ChunkResult(
                    chunk_id=chunk_id, status=contracts.ChunkStatus.RENDERED,
                    video_file=result.video_file, prompt_id="p", attempts=1,
                    errors=("the reply was lost; the job was found finished",))
            return result

    _render(project, Noting())
    records = _records(project)
    assert records["s1"]["notes"]["execution_notes"] == [
        "the reply was lost; the job was found finished"]
    assert "execution_notes" not in records["s2"]["notes"]


def test_ruling12_a_second_digest_names_the_request_without_its_seed(project):
    (one,) = _compile(project, only={"s1"}, stated={"s1": sr.ShotJob(seed=1)})
    (two,) = _compile(project, only={"s1"}, stated={"s1": sr.ShotJob(seed=2)})
    assert one.digest() != two.digest()
    assert one.to_dict()["digest_without_seed"] == two.to_dict()["digest_without_seed"]
    assert one.to_dict()["digest_without_seed"] != one.digest()
    noise = find_one_node(one.workflow, "RandomNoise")[1]["inputs"]
    assert noise["noise_seed"] == 1                       # only the digested copy lost it
    _edit(project, "raising a hand", "raising a palm")
    (word,) = _compile(project, only={"s1"}, stated={"s1": sr.ShotJob(seed=1)})
    assert word.digest() != one.digest()
    assert word.digest_without_seed() != one.digest_without_seed()


@pytest.mark.parametrize("extra", [("--compile-only",), ()], ids=["compile", "render"])
def test_ruling13_a_template_the_graph_code_refuses_exits_2(project, capsys, monkeypatch, extra):
    comfy = _fake_comfy(monkeypatch)
    graph = {k: v for k, v in template().items() if v["class_type"] != "RandomNoise"}
    broken = project / "broken.json"
    broken.write_text(json.dumps(graph))
    assert _cli(project, "--template", str(broken), *extra) == 2
    assert "RandomNoise" in capsys.readouterr().err
    assert comfy.client.workflows == []


@pytest.mark.parametrize("anchor", [True, False], ids=["anchored", "unanchored"])
def test_ruling14_the_gate_runs_on_every_attempt(project, anchor):
    client = TokenClient()
    seen: list[dict] = []
    scorer = ScriptedScorer({0: [_row(0, 10, 7.5), _row(0, 4, 2.0), _row(0, 9, 7.1)]})
    _render(project, client, only={"s1"}, scorer=scorer, retakes=2, anchor=anchor,
            gate=lambda c: seen.append(c.workflow))
    assert len(seen) == 3 and seen == client.workflows


def test_ruling14_a_gate_refusing_a_retake_stops_it(project):
    client = TokenClient()
    calls: list = []

    def gate(compiled):
        calls.append(compiled)
        if len(calls) == 2:
            raise sr.SubmissionRefused("no more")

    with pytest.raises(sr.SubmissionRefused):
        _render(project, client, only={"s1"}, scorer=ScriptedScorer({0: [_row(0, 9)]}),
                retakes=2, gate=gate)
    assert len(client.workflows) == 1


def test_ruling14_a_gate_killed_by_a_signal_is_a_refusal(project, capsys, monkeypatch):
    comfy = _real_gate(monkeypatch)
    gate = _script_gate(project, "import os, signal\nos.kill(os.getpid(), signal.SIGKILL)\n")
    assert _cli(project, "--gate", gate) == 3
    assert "refused: s1:" in capsys.readouterr().err
    assert comfy.client.workflows == []


def test_ruling14_a_garment_is_the_scripts_words(project):
    _edit(project, 'voice = "low, dry"', 'voice = "low, dry"\ngarment = "a brown wool wrap"')
    script = ss.load_script(project / "script.toml")
    parts = sr.shot_prompt_parts(script, script.shots[0])
    at = parts.index(("script", "a brown wool wrap"))
    assert parts[at - 1] == ("renderer", ", in ")


BAD_STATED = {
    "negative": ({"s1": sr.ShotJob(seed=-1)}, "seed"),
    "too_big": ({"s1": sr.ShotJob(seed=2**32)}, "seed"),
    "float": ({"s1": sr.ShotJob(seed=1.5)}, "seed"),
    "bool": ({"s1": sr.ShotJob(seed=True)}, "seed"),
    "token": ({"s1": sr.ShotJob(token="nope")}, "token"),
    "shared": ({"s1": sr.ShotJob(token=TOKEN_A), "s2": sr.ShotJob(token=TOKEN_A)}, "one token"),
}


@pytest.mark.parametrize("stated,named", BAD_STATED.values(), ids=BAD_STATED)
def test_python_callers_are_held_to_the_jobs_file_rules(project, stated, named):
    client, stager = TokenClient(), FakeStager()
    with pytest.raises(sr.SpokenRenderError, match=named):
        _render(project, client, stated=stated, stager=stager)
    assert client.workflows == [] and stager.uploads == []
    with pytest.raises(sr.SpokenRenderError, match=named):
        _compile(project, stated=stated)


# --------------------------------------------------------------------------- what a digest names


def _add_twin(project: Path) -> None:
    """A shot alike ``s1`` in everything but its id."""
    text = (project / "script.toml").read_text()
    block = text[text.index('[[shot]]\nid = "s1"'):text.index('[[shot]]\nid = "s2"')]
    (project / "script.toml").write_text(text + "\n" + block.replace('id = "s1"', 'id = "s1b"'))
    (project / "lines" / "s1b.wav").write_bytes((project / "lines" / "s1.wav").read_bytes())


def test_digest_without_seed_does_not_name_where_the_output_is_saved(project):
    _add_twin(project)
    stated = {"s1": sr.ShotJob(seed=1), "s1b": sr.ShotJob(seed=1)}
    one, twin = _compile(project, only={"s1", "s1b"}, stated=stated)
    assert [u.sha256 for u in one.uploads] == [u.sha256 for u in twin.uploads]
    assert one.prompt == twin.prompt
    assert one.digest_without_seed() == twin.digest_without_seed()
    assert one.digest() != twin.digest()                  # it still covers all that is submitted
    save = find_one_node(twin.workflow, "SaveVideo")[1]["inputs"]
    assert save["filename_prefix"] == "spoken_s1b"        # only the digested copy lost it
    _edit(project, "raising a hand", "raising a palm")    # the first shot's text only
    (word,) = _compile(project, only={"s1"}, stated=stated)
    assert word.digest() != one.digest()
    assert word.digest_without_seed() != twin.digest_without_seed()
