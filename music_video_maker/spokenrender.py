"""Render a spoken script one shot at a time, each started from its camera setup's still (#119).

**General form: a lesson captured as a linter and a guide, while the code that exercises it lives
in a private scratch driver, is half captured.** :mod:`music_video_maker.spokenscript` refuses a
dialogue script's known failures before any GPU time; this module is the path the script then
takes to become a video, so the next script gets the render as well as the refusals.

Each shot is one generation on the local graph (the committed ``workflow_api.json``, nodes found
by ``class_type``):

* the speaker's ``portrait`` as reference image 1, anyone else in frame after it;
* the finished line (synthesized elsewhere, one WAV per shot, ``<lines>/<shot id>.wav``) as the
  reference audio, padded to the shot's grid length plus a small margin;
* **the setup's still and the same line pinned at frame 0** with ``MiniMaxH3AddGuide`` between
  the reference node and the guider (:func:`anchor_setup`). Measured on three cut-backs to two
  setups, 2 seeds: started from the still, a shot's first frame scored 3.7-5.0 from it against
  27.6-44.3 without (:mod:`music_video_maker.setupmatch`); with the line pinned as well, SyncNet
  passed 3 of 6 where the line given only as a reference passed 0 of 15 (#120, #121);
* a frame count on H3's ``5 + 17k`` grid covering the line plus :data:`TAIL_SECONDS`, never under
  the 124-frame trained floor: the render is quantized, the cut is not (#100). Assembly trims
  each take to the last word plus the tail and realises ``pause_before`` as a hold on the first
  frame, because the model starts the mouth at frame 0 and leading silence in the audio is a
  mouth moving over nothing (#103, #107).

The finished lines are the only audio in the cut; everything the model generates is discarded,
the same rule as the master track on the sung path. Every take is checked with ``setupmatch``
and recorded in ``provenance.json`` as it lands, so a run that dies on shot 7 still proves 1-6.

**``--no-anchor`` pins nothing**, which is how a setup is found: the still a shot would start
from does not exist until something has put the speaker, from their portrait, in the set. Those
takes are not compared with any still, and ``provenance.json`` records ``anchored: false``.

**A retake re-cuts the whole script (#123).** ``--only`` limits what renders, never what the cut
holds: every other shot comes from its take on disk, re-checked against its still, and a shot
with no take refuses the run before any GPU time. A retake keeps the take it replaces as
``takes/<id>.seed<N>.mp4``. Before this, a one-shot retake overwrote the full cut with itself.

Local graph only, so ``local_h3`` and its authorization lock apply (:mod:`lipsync`): the anchor
is ``MiniMaxH3AddGuide``, and the hosted API has not been tried this way. Not here yet (#119):
line synthesis, a vision check on rendered shots, and a check of the
speaker's face size on the still (crop it to roughly 200 px of 480 tall; the prompt does not set
size). The setup's ``framing`` sentence holds the camera near the still; ``setupmatch`` still
checks the first frame only.
"""

from __future__ import annotations

import argparse
import copy
import logging
import math
import shutil
import subprocess
import sys
import wave
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from music_video_maker import lipsync, setupmatch, syncscore
from music_video_maker import spokenscript as ss
from music_video_maker.contracts import H3_FRAME_GRID
from music_video_maker.prompting import _framing_clause  # the #97 clause, never a second copy
from music_video_maker.provenance import (
    ShotProvenance,
    load_provenance,
    record_shot,
    sha256_file,
    utc_now_iso,
)
from music_video_maker.workflow_graph import (
    _free_node_id,  # one allocator for new node ids, shared with insert_lora
    assert_no_cloud_api_nodes,
    find_nodes_by_class_type,
    find_one_node,
    resolve_chunk_seed,
)

logger = logging.getLogger(__name__)

Workflow = dict[str, Any]
SubprocessRunner = Callable[[Sequence[str]], "subprocess.CompletedProcess"]

TAIL_SECONDS = ss.DEFAULT_TAIL_SECONDS   # the default; a script's own `tail_seconds` wins (#122)
"""Face kept after the last word."""
PAD_MARGIN_SECONDS = 0.2
"""The reference line is padded a little past the shot's own length, as measured."""
MAX_REFERENCE_IMAGES = 4
SPEAKER_TAG = " <Picture 1> is the person speaking, and <Audio 1> is their voice."

CLASS_REFERENCE = "MiniMaxH3ReferenceToVideo"
CLASS_ADD_GUIDE = "MiniMaxH3AddGuide"
CLASS_GUIDER = "BasicGuider"
CLASS_LOAD_IMAGE = "LoadImage"
CLASS_LOAD_AUDIO = "LoadAudio"
CLASS_NOISE = "RandomNoise"
CLASS_SAVE = "SaveVideo"
CLASS_UNET = "UNETLoader"
REF_IMAGE_KEY = "ref_images.ref_image_{}"
REF_AUDIO_KEY = "ref_audios.ref_audio_0"


class SpokenRenderError(RuntimeError):
    """A shot cannot be rendered as asked."""


# --------------------------------------------------------------------------- sizes


def shot_frames(seconds: float) -> int:
    """Frames to render for ``seconds`` of shot: on the grid, at least the trained floor."""
    needed = math.ceil(seconds * H3_FRAME_GRID.fps - 1e-9)
    frames = max(H3_FRAME_GRID.quantize_up(needed), H3_FRAME_GRID.trained_min_frames)
    if frames > H3_FRAME_GRID.trained_max_frames:
        raise SpokenRenderError(
            f"{seconds:.2f} s needs {frames} frames, past H3's trained "
            f"{H3_FRAME_GRID.trained_max_frames}; split the line into two shots")
    return frames


def speech_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


# --------------------------------------------------------------------------- the graph


def anchor_setup(workflow: Workflow, *, still: str, line: str | None) -> Workflow:
    """Pin ``still`` (and ``line``, when given) at frame 0, in place: a ``MiniMaxH3AddGuide``
    between the reference node's conditioning and the guider. The sampler keeps taking its latent
    from the reference node, which is what the measured graph did."""
    if find_nodes_by_class_type(workflow, CLASS_ADD_GUIDE):
        raise SpokenRenderError(f"this graph already carries a {CLASS_ADD_GUIDE}")
    ref_id, ref = find_one_node(workflow, CLASS_REFERENCE)
    _, guider = find_one_node(workflow, CLASS_GUIDER)
    if guider["inputs"].get("conditioning") != [ref_id, 0]:
        raise SpokenRenderError(
            f"{CLASS_GUIDER} does not take its conditioning from {CLASS_REFERENCE} {ref_id}; "
            "the anchor has nowhere to go in this graph")
    guide = {"positive": [ref_id, 0], "latent": [ref_id, 1], "frame_idx": 0,
             "vae": ref["inputs"]["vae"]}
    image_id = _free_node_id(workflow)
    workflow[image_id] = {"class_type": CLASS_LOAD_IMAGE, "inputs": {"image": still}}
    guide["image"] = [image_id, 0]
    if line is not None:
        if "audio_vae" not in ref["inputs"]:
            raise SpokenRenderError(f"{CLASS_REFERENCE} has no audio_vae to pin a line with")
        audio_id = _free_node_id(workflow)
        workflow[audio_id] = {"class_type": CLASS_LOAD_AUDIO, "inputs": {"audio": line}}
        guide["audio_vae"] = ref["inputs"]["audio_vae"]
        guide["audio"] = [audio_id, 0]
    guide_id = _free_node_id(workflow)
    workflow[guide_id] = {"class_type": CLASS_ADD_GUIDE, "inputs": guide}
    guider["inputs"]["conditioning"] = [guide_id, 0]
    return workflow


def build_shot_workflow(template: Workflow, *, prompt: str, width: int, height: int, frames: int,
                        seed: int, images: Sequence[str], line: str | None, still: str | None,
                        prefix: str, anchor: bool = True) -> Workflow:
    """One shot's graph from the reference-to-video template; ``template`` is not modified.
    Without ``anchor`` nothing is pinned at frame 0 and ``still`` is not used."""
    if not images:
        raise SpokenRenderError("a shot needs at least one reference image")
    workflow = copy.deepcopy(template)
    assert_no_cloud_api_nodes(workflow)
    _, ref = find_one_node(workflow, CLASS_REFERENCE)
    ri = ref["inputs"]
    ri.update(prompt=prompt, width=width, height=height, length=frames)
    first = ri.get(REF_IMAGE_KEY.format(0))
    if not first:
        raise SpokenRenderError(f"{CLASS_REFERENCE} has no {REF_IMAGE_KEY.format(0)} to fill")
    workflow[first[0]]["inputs"]["image"] = images[0]
    for i, name in enumerate(images[1:], 1):
        nid = _free_node_id(workflow)
        workflow[nid] = {"class_type": CLASS_LOAD_IMAGE, "inputs": {"image": name}}
        ri[REF_IMAGE_KEY.format(i)] = [nid, 0]
    audio_link = ri.get(REF_AUDIO_KEY)
    if line is not None:
        if not audio_link:
            raise SpokenRenderError(f"{CLASS_REFERENCE} has no {REF_AUDIO_KEY} to fill")
        workflow[audio_link[0]]["inputs"]["audio"] = line
    else:
        for key in [k for k in ri if k.startswith("ref_audios.")]:
            del ri[key]
        if audio_link and not _referenced(workflow, audio_link[0]):
            del workflow[audio_link[0]]
    find_one_node(workflow, CLASS_NOISE)[1]["inputs"]["noise_seed"] = int(seed)
    find_one_node(workflow, CLASS_SAVE)[1]["inputs"]["filename_prefix"] = prefix
    return anchor_setup(workflow, still=still, line=line) if anchor else workflow


def _referenced(workflow: Workflow, node_id: str) -> bool:
    return any(isinstance(v, list) and len(v) == 2 and v[0] == node_id
               for node in workflow.values() for v in node.get("inputs", {}).values())


def reference_cast(shot: ss.Shot) -> tuple[str, ...]:
    """Who the shot's reference images show, speaker first (the prompt calls them Picture 1)."""
    speaker = [shot.speaker] if shot.speaker else []
    order = speaker + [c for c in shot.characters if c != shot.speaker]
    return tuple(order[:MAX_REFERENCE_IMAGES])


def shot_prompt(script: ss.Script, shot: ss.Shot) -> str:
    """Description only (``compose_generation_prompt``), then the setup's framing sentence, then
    which picture and audio speak.

    The framing sentence is what keeps the camera where the still put it. Measured on two
    speakers' shots at two seeds each, everything else identical: without it the camera pulled
    back in 4 of 4 (face 200 -> 61-102 px of 480) and SyncNet passed 0; with it 0 of 4 pulled
    back, and both lines read in sync. Pinning the still at the last frame as well also held the
    framing but cost the short line its sync (offset -15 at both seeds), so it is not done.
    """
    prompt = ss.compose_generation_prompt(script, shot)
    setup = script.setups.get(shot.setup) if shot.setup else None
    if setup is not None and setup.framing:
        who = (shot.speaker,) if shot.speaker else setup.characters
        clause = _framing_clause(tuple(script.cast[k] for k in who if k in script.cast),
                                 setup.framing)
        if clause:
            prompt = prompt.rstrip()
            prompt += ("" if prompt.endswith(".") else ".") + f" {clause}."
    return prompt + SPEAKER_TAG if shot.line else prompt


# --------------------------------------------------------------------------- planning


@dataclass(frozen=True)
class PlannedShot:
    shot: ss.Shot
    index: int            # position in the script; the seed derives from it, so --only reproduces
    frames: int
    keep_seconds: float   # what the edit keeps: the line plus the tail, or the shot's seconds
    line: Path | None


def plan_shots(script: ss.Script, lines_dir: Path, *, only: Iterable[str] | None = None
               ) -> list[PlannedShot]:
    """Every shot's size and line, checked before anything renders (all or nothing)."""
    wanted = set(only) if only else None
    if wanted:
        unknown = wanted - {s.id for s in script.shots}
        if unknown:
            raise SpokenRenderError(f"no such shot(s): {sorted(unknown)}")
    plans, missing = [], []
    for index, shot in enumerate(script.shots):
        if wanted and shot.id not in wanted:
            continue
        if shot.line:
            wav = Path(lines_dir) / f"{shot.id}.wav"
            if not wav.is_file():
                missing.append(shot.id)
                continue
            keep = speech_seconds(wav) + script.tail_seconds
            plans.append(PlannedShot(shot, index, shot_frames(keep), keep, wav))
        else:
            plans.append(PlannedShot(shot, index, shot_frames(shot.seconds), shot.seconds, None))
    if missing:
        raise SpokenRenderError(f"no finished line in {lines_dir} for shot(s) {missing} "
                                "(expected <shot id>.wav)")
    return plans


# --------------------------------------------------------------------------- rendering


@dataclass(frozen=True)
class RenderedShot:
    shot_id: str
    index: int
    take: Path
    setup: str
    setup_match: setupmatch.SetupMatch | None   # None: not compared, and ``unchecked`` says why
    keep_seconds: float
    pause_before: float
    line: Path | None
    unchecked: str = ""


UNANCHORED = "rendered unanchored: no still pinned or compared"
NO_STILL = "take on disk not compared: its setup has no still"


def describe_shot(shot: RenderedShot) -> str:
    """The line the command prints for one shot of the run."""
    if shot.setup_match is not None:
        return shot.setup_match.describe()
    return f"{shot.shot_id}: {shot.unchecked} ({shot.take})"


def _default_runner(args: Sequence[str]) -> subprocess.CompletedProcess:
    return subprocess.run(list(args), capture_output=True, check=False)


def _run(runner: SubprocessRunner, args: Sequence[str]) -> None:
    result = runner(args)
    if result.returncode != 0:
        err = result.stderr
        if isinstance(err, bytes):
            err = err.decode(errors="replace")
        raise SpokenRenderError(f"ffmpeg failed ({args[-1]}): {str(err).strip()[-300:]}")


Scorer = Callable[[int, Path, Path], "syncscore.ChunkSync"]
"""``scorer(shot index, take, padded line) -> ChunkSync``: lip-sync for one speaking take,
scored against the line it was conditioned on (#109). ``syncscore.score_chunk`` behind a
closure is the real one; tests inject their own."""


def render_shots(script: ss.Script, plans: Sequence[PlannedShot], *, template: Workflow,
                 client: Any, stager: Any, out_dir: Path, seed: int, width: int, height: int,
                 runner: SubprocessRunner | None = None,
                 check: Callable[[Path, Path], setupmatch.SetupMatch] = setupmatch.check_shot,
                 provenance_path: Path | None = None, scorer: Scorer | None = None,
                 retakes: int = 0, anchor: bool = True) -> list[RenderedShot]:
    """Render each planned shot in order. The card is released (``free``) however this ends.

    With a ``scorer`` (#119 item 3), each speaking take is scored as it lands and, while it is
    flagged and ``retakes`` remain, rendered again at the next seed generation; the take it
    replaces is kept (#123). If every attempt is flagged, the **nearest miss**
    (``syncscore.choose_nearest_miss``) is moved back into place from the archive -- not
    re-rendered -- and provenance records its seed and score. A take with no face is reported,
    never retaken: SyncNet could not judge it, which is not evidence it is wrong.

    Without ``anchor`` no still is pinned, uploaded or compared; the one exception is a shot with
    nobody in it, whose still is its only reference image."""
    runner = runner or _default_runner
    out_dir = Path(out_dir)
    takes, padded = out_dir / "takes", out_dir / "lines"
    takes.mkdir(parents=True, exist_ok=True)
    padded.mkdir(parents=True, exist_ok=True)
    provenance_path = provenance_path or out_dir / "provenance.json"
    model = find_one_node(template, CLASS_UNET)[1]["inputs"].get("unet_name", "unknown")
    done: list[RenderedShot] = []
    try:
        for plan in plans:
            shot = plan.shot
            setup = script.setups[shot.setup]  # type: ignore[index]
            still = ss.setup_still_path(script, setup)
            # A shot with nobody in it (a landscape) is referenced by its own still.
            portraits = [ss.cast_portrait_path(script, script.cast[k])
                         for k in reference_cast(shot)] or [still]
            images = [stager.upload_image(p) for p in portraits]
            still_name = stager.upload_image(still) if anchor else None
            line_name, line_pad = None, None
            if plan.line is not None:
                line_pad = padded / f"{shot.id}_pad.wav"
                pad_to = plan.frames / H3_FRAME_GRID.fps + PAD_MARGIN_SECONDS
                _run(runner, lipsync.build_pad_audio_args(plan.line, line_pad, seconds=pad_to))
                line_name = stager.upload_audio(line_pad)
            inputs = {"reference_image": sha256_file(portraits[0])}
            if anchor:
                inputs["setup_still"] = sha256_file(still)
            if line_pad is not None:
                inputs["reference_audio"] = sha256_file(line_pad)
            take = takes / f"{shot.id}.mp4"
            scoring = scorer is not None and line_pad is not None
            attempts: list[dict[str, Any]] = []
            history: list[tuple[int, syncscore.ChunkSync]] = []
            for generation in range(retakes + 1 if scoring else 1):
                shot_seed = resolve_chunk_seed(seed, plan.index, reseed_generation=generation)
                workflow = build_shot_workflow(
                    template, prompt=shot_prompt(script, shot), width=width, height=height,
                    frames=plan.frames, seed=shot_seed, images=images, line=line_name,
                    still=still_name, prefix=f"spoken_{shot.id}", anchor=anchor)
                requested = utc_now_iso()
                result = client.execute(workflow, chunk_id=plan.index, output_dir=takes / "raw")
                replaced = archive_take(take, provenance_path, shot.id)
                if attempts and replaced:
                    attempts[-1]["archived"] = Path(replaced["replaced_take"])
                shutil.move(str(result.video_file), take)
                match = check(still, take) if anchor else None
                if match is None:
                    logger.info("shot %s: %s", shot.id, UNANCHORED)
                    checked: dict[str, Any] = {"anchored": False}
                else:
                    log = logger.info if match.matches else logger.warning
                    log("shot %s: %s", shot.id, match.describe())
                    checked = {"setupmatch_distance": match.distance}
                notes: dict[str, Any] = {"setup": setup.key, **checked,
                                         "seed": shot_seed, **replaced}
                row = None
                if scoring:
                    row = scorer(plan.index, take, line_pad)  # type: ignore[misc,arg-type]
                    history.append((generation, row))
                    best = row.best
                    notes.update({"sync_verdict": row.verdict,
                                  "sync_offset": best.offset if best else None,
                                  "sync_confidence": best.confidence if best else None,
                                  "sync_attempts": generation + 1})
                    logger.info("shot %s take %d: sync %s%s", shot.id, generation, row.verdict,
                                f" offset={best.offset} conf={best.confidence:.2f}"
                                if best else "")
                attempts.append({"seed": shot_seed, "match": match, "notes": notes,
                                 "task_id": getattr(result, "prompt_id", None),
                                 "requested": requested, "archived": None})
                record_shot(provenance_path, ShotProvenance(
                    shot_id=shot.id, backend=lipsync.BACKEND_LOCAL_H3, model=model,
                    tier=lipsync.TIER_DRAFT, resolution=f"{width}x{height}", frames=plan.frames,
                    fps=H3_FRAME_GRID.fps, duration_seconds=plan.frames / H3_FRAME_GRID.fps,
                    task_id=getattr(result, "prompt_id", None), requested_at_utc=requested,
                    completed_at_utc=utc_now_iso(), inputs=inputs, output_file=str(take),
                    output_sha256=sha256_file(take), notes=notes))
                if row is None or not row.flagged:
                    break
            kept = attempts[-1]
            if history and history[-1][1].flagged:
                best_generation = syncscore.choose_nearest_miss(history)
                if best_generation is not None and best_generation != history[-1][0]:
                    kept = attempts[best_generation]
                    archive_take(take, provenance_path, shot.id)
                    shutil.move(str(kept["archived"]), take)
                    kept["notes"] = {**kept["notes"], "kept_nearest_miss": True,
                                     "sync_attempts": len(history)}
                    logger.warning("shot %s: every take flagged; kept the nearest miss (seed %d)",
                                   shot.id, kept["seed"])
                    record_shot(provenance_path, ShotProvenance(
                        shot_id=shot.id, backend=lipsync.BACKEND_LOCAL_H3, model=model,
                        tier=lipsync.TIER_DRAFT, resolution=f"{width}x{height}",
                        frames=plan.frames, fps=H3_FRAME_GRID.fps,
                        duration_seconds=plan.frames / H3_FRAME_GRID.fps,
                        task_id=kept["task_id"], requested_at_utc=kept["requested"],
                        completed_at_utc=utc_now_iso(), inputs=inputs, output_file=str(take),
                        output_sha256=sha256_file(take), notes=kept["notes"]))
            pause = shot.delivery.pause_before if shot.delivery else 0.0
            done.append(RenderedShot(shot.id, plan.index, take, setup.key, kept["match"],
                                     plan.keep_seconds, pause, plan.line,
                                     "" if anchor else UNANCHORED))
    finally:
        client.free()
    return done


# --------------------------------------------------------------------------- takes on disk (#123)


def archive_take(take: Path, provenance_path: Path, shot_id: str) -> dict[str, Any]:
    """Move an existing take aside before a retake lands on its name, and say where it went.

    The archive is named for the seed ``provenance.json`` recorded for it (``<id>.seed<N>.mp4``,
    numbered on if that is taken); returns the provenance notes for the new take, empty when
    there was nothing to keep."""
    if not take.exists():
        return {}
    seed = None
    if Path(provenance_path).exists():
        records = [r for r in load_provenance(provenance_path).shots if r.shot_id == shot_id]
        seed = records[-1].notes.get("seed") if records else None
    stem = f"{shot_id}.seed{seed}" if seed is not None else f"{shot_id}.previous"
    dst, n = take.with_name(f"{stem}.mp4"), 1
    while dst.exists():
        n += 1
        dst = take.with_name(f"{stem}.{n}.mp4")
    take.rename(dst)
    logger.info("shot %s: kept the take it replaces as %s", shot_id, dst.name)
    return {"replaced_take": str(dst), "replaced_seed": seed}


def missing_takes(plans: Sequence[PlannedShot], out_dir: Path) -> list[str]:
    """Shot ids, in script order, with no take in ``out_dir/takes``."""
    takes = Path(out_dir) / "takes"
    return [p.shot.id for p in plans if not (takes / f"{p.shot.id}.mp4").is_file()]


def reuse_takes(script: ss.Script, plans: Sequence[PlannedShot], out_dir: Path, *,
                check: Callable[[Path, Path], setupmatch.SetupMatch] = setupmatch.check_shot,
                anchor: bool = True) -> list[RenderedShot]:
    """The takes already on disk for ``plans``, each re-checked against its setup's still.
    Refuses, naming them, if any shot has no take.

    Without ``anchor``, a take recorded as unanchored is not compared, and neither is one whose
    setup has no still on disk."""
    missing = missing_takes(plans, out_dir)
    if missing:
        raise SpokenRenderError(f"no take in {Path(out_dir) / 'takes'} for shot(s) {missing}")
    reused = []
    unanchored = set() if anchor else _unanchored_shots(Path(out_dir) / "provenance.json")
    for plan in plans:
        shot = plan.shot
        setup = script.setups[shot.setup]  # type: ignore[index]
        take = Path(out_dir) / "takes" / f"{shot.id}.mp4"
        still = ss.setup_still_path(script, setup)
        match, unchecked = None, ""
        if shot.id in unanchored:
            unchecked = UNANCHORED
        elif not anchor and not still.is_file():
            unchecked = NO_STILL
        else:
            match = check(still, take)
            log = logger.info if match.matches else logger.warning
            log("shot %s (take on disk): %s", shot.id, match.describe())
        pause = shot.delivery.pause_before if shot.delivery else 0.0
        reused.append(RenderedShot(shot.id, plan.index, take, setup.key, match,
                                   plan.keep_seconds, pause, plan.line, unchecked))
    return reused


def _unanchored_shots(provenance_path: Path) -> set[str]:
    """Shot ids whose take on disk ``provenance.json`` records as rendered with nothing pinned."""
    if not provenance_path.exists():
        return set()
    return {r.shot_id for r in load_provenance(provenance_path).shots
            if r.notes.get("anchored") is False}


# --------------------------------------------------------------------------- assembly


def build_segment_args(take: Path, line: Path | None, dst: Path, *, keep_seconds: float,
                       pause_before: float, width: int, height: int) -> list[str]:
    """One shot of the cut: trimmed to ``keep_seconds``, ``pause_before`` held on the first frame,
    and the finished line (or silence) as its only audio."""
    vf = (f"scale={width}:{height}:flags=lanczos:force_original_aspect_ratio=decrease,"
          f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,fps={H3_FRAME_GRID.fps},format=yuv420p")
    if pause_before:
        vf += f",tpad=start_mode=clone:start_duration={pause_before:g}"
    total = keep_seconds + pause_before
    if line is not None:
        ms = int(round(pause_before * 1000))
        audio_in = ["-i", str(line)]
        af = (f"adelay={ms}|{ms},apad=whole_dur={total:.3f},aresample=48000,"
              "aformat=channel_layouts=stereo")
    else:
        audio_in = ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
        af = "aresample=48000,aformat=channel_layouts=stereo"
    return ["ffmpeg", "-y", "-v", "error", "-i", str(take), *audio_in,
            "-map", "0:v", "-map", "1:a", "-vf", vf, "-af", af, "-t", f"{total:.3f}",
            "-c:v", "libx264", "-crf", "17", "-preset", "medium",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", str(dst)]


def assemble(script: ss.Script, rendered: Sequence[RenderedShot], out_dir: Path, *, width: int,
             height: int, runner: SubprocessRunner | None = None) -> Path:
    """The cut, in script order: every rendered shot trimmed and concatenated."""
    runner = runner or _default_runner
    segments = Path(out_dir) / "segments"
    segments.mkdir(parents=True, exist_ok=True)
    parts = []
    for shot in sorted(rendered, key=lambda r: r.index):
        dst = segments / f"{shot.shot_id}.mp4"
        _run(runner, build_segment_args(shot.take, shot.line, dst, keep_seconds=shot.keep_seconds,
                                        pause_before=shot.pause_before, width=width, height=height))
        parts.append(dst)
    listing = segments / "concat.txt"
    listing.write_text("".join(f"file '{p}'\n" for p in parts))
    cut = Path(out_dir) / "spoken_cut.mp4"
    ambience = ss.ambience_path(script)
    finishing = ambience is not None or script.loudness_lufs is not None
    joined = Path(out_dir) / "spoken_cut_unmixed.mp4" if finishing else cut
    _run(runner, ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
                  "-c", "copy", str(joined)])
    if finishing:
        _run(runner, build_finish_args(joined, cut, ambience=ambience,
                                       ambience_db=script.ambience_db,
                                       loudness_lufs=script.loudness_lufs))
    return cut


def build_finish_args(cut: Path, dst: Path, *, ambience: Path | None, ambience_db: float,
                      loudness_lufs: float | None) -> list[str]:
    """The finishing pass (#119): an ambience bed looped under the lines at ``ambience_db``,
    and/or the whole mix normalised to ``loudness_lufs`` integrated (EBU R128, single-pass
    ``loudnorm``, true peak -1.5 dBTP). The picture is copied, never re-encoded; the lines
    stay the only *speech* in the cut -- the bed is room tone the author chose."""
    inputs = ["-i", str(cut)]
    graph = []
    last = "[0:a]"
    if ambience is not None:
        inputs += ["-stream_loop", "-1", "-i", str(ambience)]
        graph.append(f"[1:a]volume={ambience_db:g}dB,aresample=48000,"
                     "aformat=channel_layouts=stereo[bed]")
        graph.append(f"{last}[bed]amix=inputs=2:duration=first:dropout_transition=0:"
                     "normalize=0[mixed]")
        last = "[mixed]"
    if loudness_lufs is not None:
        graph.append(f"{last}loudnorm=I={loudness_lufs:g}:TP=-1.5:LRA=11,aresample=48000[out]")
        last = "[out]"
    return ["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", ";".join(graph),
            "-map", "0:v", "-map", last, "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-ar", "48000", "-shortest", str(dst)]


@dataclass(frozen=True)
class Cut:
    path: Path
    shots: list[RenderedShot]   # every shot in the cut, in script order


def assemble_cut(script: ss.Script, plans: Sequence[PlannedShot],
                 rendered: Sequence[RenderedShot], out_dir: Path, *, width: int, height: int,
                 runner: SubprocessRunner | None = None,
                 check: Callable[[Path, Path], setupmatch.SetupMatch] = setupmatch.check_shot,
                 anchor: bool = True) -> Cut:
    """The cut of the whole script: this run's renders, and the take on disk for every shot it
    did not render (re-checked). Refuses before writing anything if a shot has no take."""
    fresh = {r.shot_id for r in rendered}
    reused = reuse_takes(script, [p for p in plans if p.shot.id not in fresh], out_dir,
                         check=check, anchor=anchor)
    shots = sorted([*rendered, *reused], key=lambda r: r.index)
    return Cut(assemble(script, shots, out_dir, width=width, height=height, runner=runner), shots)


# --------------------------------------------------------------------------- CLI


SPAN_MARGIN_SECONDS = 0.3
"""Scored past the line's last word with ``--sync-span``, so its closing syllable is inside."""


def line_span_seconds(line: Path) -> float:
    """Where the padded line's speech ends, plus a margin, never under the 3 s SyncNet was
    measured to agree at (#120): the span ``--sync-span`` scores instead of the whole take."""
    import array as _array
    import wave as _wave

    with _wave.open(str(line), "rb") as handle:
        rate = handle.getframerate()
        samples = _array.array("h")
        samples.frombytes(handle.readframes(handle.getnframes()))
    level = int(0.02 * 32767)
    last = next((i for i in range(len(samples) - 1, -1, -1) if abs(samples[i]) > level), 0)
    return max(syncscore.MIN_SPAN_SECONDS, last / rate + SPAN_MARGIN_SECONDS)


def _syncnet_scorer(install: syncscore.SyncNetInstall, work_dir: Path, *, offset_limit: int,
                    confidence_floor: float, span: bool = False
                    ) -> Scorer:  # pragma: no cover - runs SyncNet
    """The real :data:`Scorer`: ``syncscore.score_chunk`` re-judged at this run's thresholds;
    with ``span``, only the part of the take that carries the line is scored."""
    import dataclasses

    work_dir.mkdir(parents=True, exist_ok=True)

    def score(index: int, take: Path, line: Path) -> syncscore.ChunkSync:
        row = syncscore.score_chunk(index, take, line, install, work_dir=work_dir,
                                    span_seconds=line_span_seconds(line) if span else None)
        verdict = syncscore.judge(row.best, offset_limit=offset_limit,
                                  confidence_floor=confidence_floor)
        return dataclasses.replace(row, verdict=verdict)

    return score


def main(argv: list[str] | None = None) -> int:
    """``python -m music_video_maker.spokenrender SCRIPT --lines DIR --out DIR --h3-authorization
    FILE``: exit 0 rendered and every compared shot opens on its still, 1 rendered with a setup
    mismatch, 2 refused before rendering. ``--no-anchor`` pins and compares nothing."""
    from music_video_maker import config
    from music_video_maker.custody import CustodyError, preflight_free_vram
    from music_video_maker.execution import ComfyUIExecutionClient
    from music_video_maker.hardware import PROFILE_RTX_4090_24GB
    from music_video_maker.staging import ComfyUIAssetStager
    from music_video_maker.workflow_graph import WorkflowGraphError, load_workflow_template

    parser = argparse.ArgumentParser(prog="python -m music_video_maker.spokenrender",
                                     description="Render a spoken script shot by shot.")
    parser.add_argument("script", type=Path)
    parser.add_argument("--lines", type=Path, required=True, help="<shot id>.wav per spoken shot")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--h3-authorization", type=Path, required=True)
    parser.add_argument("--template", type=Path, default=Path("workflow_api.json"))
    parser.add_argument("--comfyui", default=config.DEFAULT_COMFYUI_URL)
    parser.add_argument("--only", default="",
                        help="comma-separated shot ids to render; the cut still holds every "
                             "shot, from the takes on disk")
    parser.add_argument("--sync", type=Path, default=None, metavar="SYNCNET_ROOT",
                        help="score each speaking take with SyncNet (a syncnet_python checkout)")
    parser.add_argument("--sync-python", type=Path, default=None,
                        help="the python that runs SyncNet (default: the checkout's venv)")
    parser.add_argument("--retakes", type=int, default=0,
                        help="with --sync: retake a flagged speaking shot up to N times, then "
                             "keep the nearest miss (#119)")
    parser.add_argument("--sync-span", action="store_true",
                        help="with --sync: score only the span carrying the line (>= 3 s), not "
                             "the padded tail; judge it on the offset (#120)")
    parser.add_argument("--offset-limit", type=int, default=syncscore.OFFSET_LIMIT)
    parser.add_argument("--confidence-floor", type=float, default=syncscore.CONFIDENCE_FLOOR,
                        help="#120: the 3.0 floor flags short lines a viewer passed; lower it "
                             "deliberately, after looking")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--no-assemble", action="store_true",
                      help="render and write no cut (e.g. trying a few shots first)")
    mode.add_argument("--assemble-only", action="store_true",
                      help="render nothing: cut the takes on disk")
    parser.add_argument("--no-anchor", action="store_true",
                        help="pin no setup still at frame 0 and compare none: for finding a "
                             "setup, before its still exists")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--width", type=int, default=864)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--min-free-vram-gb", type=float, default=16.0)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    def refuse(message: str) -> int:
        sys.stderr.write(f"{message}\n")
        return 2

    if args.retakes and args.sync is None:
        return refuse("--retakes needs --sync SYNCNET_ROOT: a retake is decided by a score")
    if args.retakes < 0:
        return refuse("--retakes must be 0 or more")
    try:
        script = ss.load_script(args.script)
        lipsync.validate_settings(lipsync.LipSyncSettings(
            backend=lipsync.BACKEND_LOCAL_H3, tier=lipsync.TIER_DRAFT,
            h3_authorization_file=args.h3_authorization))
        findings = ss.lint_script(script, for_render=True)
        if args.no_anchor:
            findings = [f for f in findings if f.rule != "setup-still-missing"]
        ss.require_clean(findings)
        only = {s for s in args.only.split(",") if s} or None
        if args.assemble_only and only:
            parser.error("--assemble-only renders nothing, so --only has nothing to limit")
        # The cut needs every shot's line, so a run that assembles plans the whole script.
        all_plans = (plan_shots(script, args.lines) if not args.no_assemble
                     else plan_shots(script, args.lines, only=only))
        plans = ([] if args.assemble_only
                 else [p for p in all_plans if only is None or p.shot.id in only])
        if not args.no_assemble:
            rendering = {p.shot.id for p in plans}
            missing = missing_takes([p for p in all_plans if p.shot.id not in rendering],
                                    args.out)
            if missing:
                hint = ("" if args.assemble_only else
                        "; render them too, or pass --no-assemble to render without a cut")
                raise SpokenRenderError(
                    f"the cut needs a take for every shot: none on disk in "
                    f"{args.out / 'takes'} for {missing}{hint}")
        if args.no_anchor:
            # Unpinned, a shot with nobody in it has nothing left to refer to but its still.
            bare = [p.shot.id for p in plans if not reference_cast(p.shot) and not
                    ss.setup_still_path(script, script.setups[p.shot.setup]).is_file()]
            if bare:
                raise SpokenRenderError(
                    f"shot(s) {bare} have nobody in them, so their setup's still is their only "
                    "reference image and it does not exist; leave them out with --only")
        template = None if args.assemble_only else load_workflow_template(args.template)
    except (ss.SpokenScriptError, lipsync.LipSyncError, SpokenRenderError,
            WorkflowGraphError) as exc:
        return refuse(str(exc))
    rendered: list[RenderedShot] = []
    if plans:
        stager = ComfyUIAssetStager(args.comfyui)
        try:
            preflight_free_vram(stager.session, args.comfyui,
                                min_free_vram_gb=args.min_free_vram_gb,
                                hardware=PROFILE_RTX_4090_24GB)
        except CustodyError as exc:
            return refuse(str(exc))
        client = ComfyUIExecutionClient(args.comfyui)
        scorer = None
        if args.sync is not None:
            try:
                install = syncscore.SyncNetInstall.locate(args.sync, args.sync_python)
            except syncscore.SyncNetError as exc:
                return refuse(str(exc))
            scorer = _syncnet_scorer(install, args.out / "sync",
                                     offset_limit=args.offset_limit,
                                     confidence_floor=args.confidence_floor,
                                     span=args.sync_span)
        rendered = render_shots(script, plans, template=template, client=client, stager=stager,
                                out_dir=args.out, seed=args.seed, width=args.width,
                                height=args.height, scorer=scorer, retakes=args.retakes,
                                anchor=not args.no_anchor)
    shots = rendered
    if not args.no_assemble:
        cut = assemble_cut(script, all_plans, rendered, args.out, width=args.width,
                           height=args.height, anchor=not args.no_anchor)
        shots = cut.shots
    for shot in shots:
        sys.stdout.write(describe_shot(shot) + "\n")
    if not args.no_assemble:
        sys.stdout.write(f"cut: {cut.path}\n")
    return 0 if all(s.setup_match is None or s.setup_match.matches for s in shots) else 1


if __name__ == "__main__":
    raise SystemExit(main())
