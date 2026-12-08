"""Lyric subtitles in the finished video (issue #131). Synthetic text only."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from music_video_maker import final_subtitles as fs
from music_video_maker.assembly import (
    assemble_final_video,
    build_concat_args,
    build_mux_args,
)
from music_video_maker.config import RunConfig
from tests.test_alignment_preview import _result, _seg
from tests.test_assembly import _chunk, _FakeRunner
from tests.test_assembly import _result as _chunk_result

OLD_MUX = [
    "ffmpeg", "-y", "-i", "/o/v.mp4", "-i", "/a/m.wav", "-map", "0:v", "-map", "1:a",
    "-c:v", "copy", "-c:a", "aac", "-b:a", "320k", "-shortest", "/o/final_video.mp4",
]


def test_mux_args_without_subtitles_are_byte_identical_to_before():
    assert build_mux_args(Path("/o/v.mp4"), Path("/a/m.wav"), Path("/o/final_video.mp4")) == OLD_MUX
    assert build_mux_args(
        Path("/o/v.mp4"), Path("/a/m.wav"), Path("/o/final_video.mp4"), ()
    ) == OLD_MUX


def test_mux_args_with_subtitles_copy_video_and_label_streams():
    argv = build_mux_args(
        Path("/o/v.mp4"), Path("/a/m.wav"), Path("/o/final_video.mp4"),
        [(Path("/s/0.srt"), "Spine", "eng"), (Path("/s/1.srt"), "Words", "eng")],
    )
    assert argv[argv.index("-c:v") + 1] == "copy"
    assert argv.count("-i") == 4
    assert [
        argv[i] for i in range(argv.index("-map"), argv.index("-map") + 8)
    ] == ["-map", "0:v", "-map", "1:a", "-map", "2:s", "-map", "3:s"]
    assert "title=Spine" in argv and "title=Words" in argv
    assert argv.count("language=eng") == 2
    assert argv[argv.index("-c:s") + 1] == "mov_text"
    assert "-an" not in argv and argv[-1] == "/o/final_video.mp4"


def _run_assembly(tmp_path, master, **kwargs):
    chunks = [_chunk(0)]
    results = {0: _chunk_result(0, video_file=tmp_path / "c0.mp4")}
    runner = _FakeRunner()
    out = assemble_final_video(
        chunks, results, master, tmp_path / "final", runner=runner,
        check_luminance=False, check_scene_cuts=False, **kwargs,
    )
    return out, runner


def test_assembly_with_subtitles_off_issues_the_same_calls(tmp_path):
    master = tmp_path / "m.wav"
    master.write_bytes(b"x")
    base, base_runner = _run_assembly(tmp_path, master)
    off, off_runner = _run_assembly(tmp_path, master, subtitles=())
    assert off_runner.calls == base_runner.calls
    assert off.mux_args == base.mux_args


def test_silent_output_ignores_streams_with_a_warning(tmp_path, caplog):
    out, runner = _run_assembly(tmp_path, None, subtitles=[(Path("/s/0.srt"), "Spine", "eng")])
    assert len(runner.calls) == 1 and out.mux_args == ()
    assert runner.calls[0] == build_concat_args(out.concat_file, out.output_video)
    assert "not embedded" in caplog.text


def test_write_subtitles_sidecars_and_streams(tmp_path):
    outputs = fs.write_subtitles(_result(), tmp_path / "final", "final_video", language="eng")
    names = {p.name for p in outputs.sidecars}
    assert {"final_video.srt", "final_video.vtt", "final_video.spine.srt",
            "final_video.counterpoint-1.vtt", "final_video.words.srt"} <= names
    # spine, one counterpoint strand, words
    assert [t for _, t, _ in outputs.streams][0] == "Spine"
    assert outputs.streams[1][1].startswith("Counterpoint 1")
    assert outputs.streams[-1][1] == "Words"
    assert {lang for _, _, lang in outputs.streams} == {"eng"}
    spine = (tmp_path / "final" / "final_video.spine.srt").read_text()
    assert "A line before the block" in spine


def test_embedded_streams_end_past_the_track_so_shortest_keeps_the_video(tmp_path):
    outputs = fs.write_subtitles(_result(), tmp_path, "final_video")
    track = _result().track_duration
    for path, _, _ in outputs.streams:
        arrows = [ln for ln in path.read_text().splitlines() if " --> " in ln]
        last_end = arrows[-1].split(" --> ")[1]
        h, m, rest = last_end.split(":")
        assert int(h) * 3600 + int(m) * 60 + float(rest.replace(",", ".")) >= track + 30


def test_plain_alignment_gives_spine_and_words_only(tmp_path):
    from music_video_maker.contracts import AlignmentResult

    plain = AlignmentResult(segments=(_seg(0, "just one line", 0.5, 2.0),), track_duration=3.0)
    outputs = fs.write_subtitles(plain, tmp_path, "final_video")
    assert [t for _, t, _ in outputs.streams] == ["Spine", "Words"]


def test_language_code():
    assert fs.language_code("English") == "eng"
    assert fs.language_code("Klingon") == "und"


def test_config_default_off_and_parsed():
    assert RunConfig.__dataclass_fields__["subtitles"].default is False


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_real_ffmpeg_embeds_streams_and_copies_video(tmp_path):
    video, audio = tmp_path / "v.mp4", tmp_path / "a.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc=s=64x64:r=24:d=14", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    str(video)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=d=12",
                    str(audio)], check=True)
    outputs = fs.write_subtitles(_result(), tmp_path, "final_video", language="eng")
    out = tmp_path / "out.mp4"
    subprocess.run(build_mux_args(video, audio, out, outputs.streams)
                   + [], check=True, capture_output=True)
    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,codec_name:stream_tags=handler_name,language:format=duration",
         "-of", "json", str(out)], check=True, capture_output=True, text=True).stdout)
    kinds = [(s["codec_type"], s["codec_name"]) for s in probe["streams"]]
    assert kinds == [("video", "h264"), ("audio", "aac")] + [("subtitle", "mov_text")] * 3
    assert [s["tags"]["handler_name"] for s in probe["streams"][2:]][0] == "Spine"
    assert {s["tags"]["language"] for s in probe["streams"][2:]} == {"eng"}
    assert float(probe["format"]["duration"]) == pytest.approx(12.0, abs=0.2)
