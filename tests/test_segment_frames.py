"""A segment that is exactly one chunk, and the envelope checked at plan time (#111).

**General form:** if a caller has to fake a timeline to stop the slicer doing something unsafe,
the slicer's defaults are the defect. A consumer rendering an 87 s monologue as one segment per
chunk padded every segment's audio with a whole silent filler chunk and pinned both in a shot
plan, then rendered ``--only-chunks 0`` so the filler never ran. ``frames = N`` says the same
thing in one line: this segment is one chunk of N frames, and anything else is refused.

The second half: the envelope gate (#24, #98) refused an unproven chunk only once a render had
started, so ``--prepare`` showed a 243-frame plan as if it were fine. Every timeline's chunks
are now checked against the proven envelope at plan time, and the result is reported.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from music_video_maker import cli
from music_video_maker.timelines import Segment, TimelineError, build_segment, plan_timelines
from tests.harness.factories import write_silent_wav
from tests.test_cli import _raw_result
from tests.test_prologue_cli import PerAudioAlignModel, PrologueRig


def _raw(**extra):
    return {"name": "line_01", "audio": "a.wav", "script": "a.txt", **extra}


# --------------------------------------------------------------------------- the field


def test_frames_is_read_and_reaches_the_timeline(tmp_path: Path):
    seg = build_segment(_raw(frames=141), 0)
    assert seg.frames == 141
    assert build_segment(_raw(), 0).frames is None


@pytest.mark.parametrize("bad", [140, 100, 379, True, 141.0, "141"])
def test_frames_must_be_a_trained_grid_length(bad):
    with pytest.raises(TimelineError, match="frames"):
        build_segment(_raw(frames=bad), 0)


# --------------------------------------------------------------------------- the rig


def _one_chunk_rig(tmp_path: Path, *, seconds: float, frames: int = 141,
                   line_end: float = 2.5) -> PrologueRig:
    rig = PrologueRig(tmp_path, with_prologue=False)
    audio = write_silent_wav(tmp_path / "audio" / "line_01.wav", seconds=seconds)
    script = tmp_path / "line_01.txt"
    script.write_text("This transmission will not be repeated\n")
    rig.align_model = PerAudioAlignModel({
        "master.wav": rig.align_model._by_name["master.wav"],
        "line_01.wav": _raw_result([("this transmission will not be repeated", 0.1, line_end)]),
    })
    rig.config = replace(rig.config, segments=(
        Segment(name="line_01", audio=audio, script=script, position="before", frames=frames),
    ))
    return rig


def _prepared(rig: PrologueRig, name: str):
    return next(p for t, p in cli.prepare_timelines(rig.config, align_model=rig.align_model)
                if t.name == name)


def test_a_short_line_becomes_exactly_one_chunk_of_its_frames(tmp_path: Path):
    rig = _one_chunk_rig(tmp_path, seconds=3.0)
    timeline = next(t for t in plan_timelines(rig.config) if t.name == "line_01")
    assert timeline.frames == 141
    chunks = _prepared(rig, "line_01").chunks
    assert [(c.chunk_id, c.frame_count) for c in chunks] == [(0, 141)]
    assert chunks[0].start == 0.0
    assert chunks[0].end == pytest.approx(141 / 24)


@pytest.mark.parametrize("frames", [124, 158])
def test_the_chunk_is_the_length_asked_for(tmp_path: Path, frames: int):
    rig = _one_chunk_rig(tmp_path, seconds=3.0, frames=frames)
    assert [c.frame_count for c in _prepared(rig, "line_01").chunks] == [frames]


def test_audio_longer_than_its_one_chunk_is_refused_naming_the_numbers(tmp_path: Path):
    rig = _one_chunk_rig(tmp_path, seconds=7.0, line_end=6.8)
    with pytest.raises(cli.PipelineError) as err:
        cli.prepare_timelines(rig.config, align_model=rig.align_model)
    message = str(err.value)
    assert "line_01" in message and "141" in message
    assert "7.000" in message and "5.875" in message


def test_a_frames_segment_ignores_no_plan_lengths_silently(tmp_path: Path):
    rig = _one_chunk_rig(tmp_path, seconds=3.0)
    plan = tmp_path / "line_01_plan.toml"
    plan.write_text('[[shot]]\nchunk_id = 0\nstart = 0.0\nlength_seconds = 5.166666666666667\n'
                    'shot = ""\n')
    seg = replace(rig.config.segments[0], shot_plan=plan)
    rig.config = replace(rig.config, segments=(seg,))
    timeline = next(t for t in plan_timelines(rig.config) if t.name == "line_01")
    with pytest.raises(cli.PipelineError, match="length_seconds"):
        cli._align_and_slice_timeline(rig.config, timeline, align_model=rig.align_model)


def test_without_frames_a_segment_slices_exactly_as_before(tmp_path: Path):
    rig = _one_chunk_rig(tmp_path, seconds=3.0)
    rig.config = replace(rig.config,
                         segments=(replace(rig.config.segments[0], frames=None),))
    assert len(_prepared(rig, "line_01").chunks) >= 1


# --------------------------------------------------------------------------- envelope at plan time


def test_prepare_reports_every_timelines_unproven_chunks(tmp_path: Path, caplog):
    # The rig renders at the template's 1344x768, where doris is proven only to 141 frames,
    # so a 158-frame line and the song's 175-frame chunks are both unproven.
    rig = _one_chunk_rig(tmp_path, seconds=3.0, frames=158)
    rig.config = replace(rig.config, acknowledge_unproven_envelope=False)
    with caplog.at_level("ERROR"):
        prepared = dict(cli.prepare_timelines(rig.config, align_model=rig.align_model))
    by_name = {t.name: p for t, p in prepared.items()}
    assert by_name["line_01"].envelope_misses
    assert by_name["song"].envelope_misses
    assert "Timeline 'line_01'" in caplog.text and "will refuse" in caplog.text


def test_prepare_says_nothing_about_the_envelope_inside_it(tmp_path: Path, caplog):
    rig = _one_chunk_rig(tmp_path, seconds=3.0)
    rig.config = replace(rig.config, render_width=864, render_height=480,
                         acknowledge_unproven_envelope=False)
    with caplog.at_level("ERROR"):
        prepared = cli.prepare_timelines(rig.config, align_model=rig.align_model)
    line = next(p for t, p in prepared if t.name == "line_01")
    assert line.envelope_misses == ()
    assert "Timeline 'line_01'" not in caplog.text


# --------------------------------------------------------------------------- --review per timeline


def test_review_of_a_segment_describes_that_segments_chunks(tmp_path: Path):
    from music_video_maker.review import build_review

    rig = _one_chunk_rig(tmp_path, seconds=3.0)
    data = build_review(rig.config, align_model=rig.align_model, timeline="line_01")
    assert [(c.chunk_id, c.frame_count) for c in data.chunks] == [(0, 141)]
    song = build_review(rig.config, align_model=rig.align_model)
    assert [c.frame_count for c in song.chunks] != [141]


def test_review_of_an_unknown_timeline_is_refused(tmp_path: Path):
    from music_video_maker.review import build_review

    rig = _one_chunk_rig(tmp_path, seconds=3.0)
    with pytest.raises(cli.PipelineError, match="nope"):
        build_review(rig.config, align_model=rig.align_model, timeline="nope")


def test_review_carries_the_envelope_misses(tmp_path: Path):
    from music_video_maker.review import build_review, render_review_html, render_review_json

    rig = _one_chunk_rig(tmp_path, seconds=3.0, frames=158)
    rig.config = replace(rig.config, acknowledge_unproven_envelope=False)
    data = build_review(rig.config, align_model=rig.align_model, timeline="line_01")
    assert data.envelope_misses and data.envelope_misses[0].frames == 158
    assert "158 frames" in render_review_html(data)
    assert '"envelope_misses"' in render_review_json(data)


def test_cli_review_writes_one_review_per_timeline(tmp_path: Path, monkeypatch):
    from music_video_maker import review

    rig = _one_chunk_rig(tmp_path, seconds=3.0)
    seen: list[str | None] = []
    real = review.build_review

    def fake(config, *, from_plan=None, timeline=None, align_model=None):
        seen.append(timeline)
        return real(config, from_plan=from_plan, timeline=timeline,
                    align_model=rig.align_model)

    monkeypatch.setattr(review, "build_review", fake)
    monkeypatch.setattr(cli, "load_config", lambda path: rig.config)
    out = tmp_path / "out" / "review"
    assert cli.main(["--config", "run.toml", "--review", str(out)]) == 0
    assert seen == [None, "line_01"]
    assert (tmp_path / "out" / "review.html").is_file()
    assert (tmp_path / "out" / "review__line_01.html").is_file()
    assert (tmp_path / "out" / "review__line_01.json").is_file()


def test_cli_review_with_a_timeline_writes_only_that_one(tmp_path: Path, monkeypatch):
    from music_video_maker import review

    rig = _one_chunk_rig(tmp_path, seconds=3.0)
    real = review.build_review
    monkeypatch.setattr(review, "build_review",
                        lambda config, *, from_plan=None, timeline=None, align_model=None:
                        real(config, from_plan=from_plan, timeline=timeline,
                             align_model=rig.align_model))
    monkeypatch.setattr(cli, "load_config", lambda path: rig.config)
    out = tmp_path / "out" / "review"
    assert cli.main(["--config", "run.toml", "--review", str(out), "--timeline", "line_01"]) == 0
    assert (tmp_path / "out" / "review.html").is_file()
    assert not (tmp_path / "out" / "review__line_01.html").exists()
    import json
    data = json.loads((tmp_path / "out" / "review.json").read_text())
    assert [c["frame_count"] for c in data["chunks"]] == [141]
