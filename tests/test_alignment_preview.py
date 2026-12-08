"""Tests for the alignment preview (issue #129): subtitles, a soft-subtitled MP4 and a tick track.

Offline: alignments are built by hand or through a fake stable-ts model, and ffmpeg is a fake
runner that records argv. One test, marked ``integration``, runs the real ffmpeg and checks
the MP4 carries its subtitle streams.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import wave
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from music_video_maker import alignment_preview as ap
from music_video_maker.alignment import ConcurrentSegment, CounterpointAlignmentResult
from music_video_maker.contracts import AlignedSegment, AlignmentResult, WordTiming
from tests.harness.factories import write_silent_wav

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "lyrics"
ANCHORS_FIXTURE = FIXTURES / "simultaneously_anchors.txt"


def _seg(index, text, start, end, characters=("Dianne",)):
    words = text.split()
    step = (end - start) / len(words)
    timed = tuple(
        WordTiming(w, round(start + i * step, 6), round(start + (i + 1) * step, 6))
        for i, w in enumerate(words)
    )
    return AlignedSegment(index=index, text=text, start=start, end=end, words=timed,
                          characters=tuple(characters))


def _conc(index, text, start, end, *, placement="anchored", anchors=3, spine=(1,)):
    base = _seg(index, text, start, end, characters=("Marcus",))
    return ConcurrentSegment(
        index=base.index, text=base.text, start=base.start, end=base.end, words=base.words,
        characters=base.characters, spine_segment_indices=spine, stream_index=1,
        block_index=0, placement=placement, anchor_count=anchors if placement == "anchored" else 0,
    )


def _result(placement="anchored"):
    spine = (
        _seg(0, "A line before the block", 1.0, 4.0),
        _seg(1, "Free your mind", 5.0, 7.0, characters=("Dianne", "Marcus")),
        _seg(2, "while there's time", 7.5, 9.0, characters=("Dianne", "Marcus")),
    )
    counter = (
        _conc(3, "if there's a time for confession", 5.5, 8.0, placement=placement, spine=(1, 2)),
        _conc(4, "every word you ever said", 8.0, 10.0, placement=placement, spine=(2,)),
    )
    return CounterpointAlignmentResult(segments=spine, track_duration=12.0,
                                       concurrent_segments=counter)


class _Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, argv):
        self.calls.append(list(argv))
        out = Path(argv[-1])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"fake")
        return subprocess.CompletedProcess(argv, 0, b"", b"")


# --------------------------------------------------------------------------- timestamps


def test_timestamps_srt_and_vtt():
    assert ap.srt_time(0) == "00:00:00,000"
    assert ap.srt_time(3725.4567) == "01:02:05,457"
    assert ap.vtt_time(65.0) == "00:01:05.000"
    assert ap.srt_time(-0.2) == "00:00:00,000"


def test_song_clock_reads_like_the_window_flag():
    assert ap.song_clock(133.4) == "2:13.40"
    assert ap.song_clock(5.0) == "0:05.00"


# --------------------------------------------------------------------------- tracks


def test_tracks_split_spine_and_each_strand_with_placement_marked():
    tracks = ap.build_tracks(_result())
    assert [t.key for t in tracks] == ["spine", "counterpoint-1"]
    spine, counter = tracks
    assert spine.title == "Spine"
    assert counter.title == "Counterpoint 1: Marcus (anchored)"
    assert [c.text for c in spine.cues] == [
        "A line before the block", "Free your mind", "while there's time"]
    # A spine line inside a block says so; one outside does not.
    assert spine.cues[0].label == "Dianne"
    assert spine.cues[1].label == "Dianne & Marcus (spine)"
    assert counter.cues[0].label == "Marcus (anchored, 3 anchors)"
    assert counter.cues[0].song_start == 5.5


def test_proportional_strand_says_proportional():
    counter = ap.build_tracks(_result(placement="proportional"))[1]
    assert counter.cues[0].label == "Marcus (proportional)"
    assert counter.title == "Counterpoint 1: Marcus (proportional)"


def test_plain_alignment_gives_a_spine_track_only():
    plain = AlignmentResult(segments=(_seg(0, "just one line", 0.5, 2.0),), track_duration=3.0)
    tracks = ap.build_tracks(plain)
    assert [t.key for t in tracks] == ["spine"]
    assert tracks[0].cues[0].label == "Dianne"


def test_strands_from_two_blocks_share_a_track_when_the_singer_matches():
    first = _result()
    again = _conc(9, "lifting off the old depression", 20.0, 22.0, spine=(5,))
    again = ConcurrentSegment(**{**asdict(again), "block_index": 1,
                                 "words": again.words, "characters": again.characters,
                                 "spine_segment_indices": again.spine_segment_indices})
    result = CounterpointAlignmentResult(
        segments=first.segments, track_duration=30.0,
        concurrent_segments=first.concurrent_segments + (again,))
    counter = ap.build_tracks(result)[1]
    assert len(counter.cues) == 3


def test_window_clips_and_shifts_cues_to_the_preview_clock():
    tracks = ap.build_tracks(_result(), window=(6.0, 9.5))
    spine = tracks[0]
    assert [c.text for c in spine.cues] == ["Free your mind", "while there's time"]
    assert spine.cues[0].start == 0.0 and spine.cues[0].end == 1.0
    assert spine.cues[0].song_start == 5.0
    assert spine.cues[1].start == pytest.approx(1.5)
    counter = tracks[1]
    assert counter.cues[-1].end == pytest.approx(3.5)


def test_word_track_marks_the_current_word():
    words = ap.build_word_cues(ap.build_tracks(_result(), window=(5.0, 7.0)))
    first = words[0]
    assert first.start == 0.0
    assert first.text == "[Free] your mind"
    assert first.label == "Dianne & Marcus (spine)"
    # Counterpoint words are in the same list, labelled with their strand.
    assert any(w.label.startswith("Marcus (anchored") for w in words)


# --------------------------------------------------------------------------- rendering


def test_srt_one_cue_per_line_with_label_and_song_time():
    srt = ap.render_srt(ap.build_tracks(_result())[1].cues)
    blocks = srt.strip().split("\n\n")
    assert len(blocks) == 2
    assert blocks[0].splitlines() == [
        "1",
        "00:00:05,500 --> 00:00:08,000",
        "0:05.50 Marcus (anchored, 3 anchors)",
        "if there's a time for confession",
    ]


def test_vtt_header_and_escaping():
    cue = ap.Cue(start=0.0, end=1.0, text="you & <me>", label="A", song_start=0.0)
    vtt = ap.render_vtt([cue])
    assert vtt.startswith("WEBVTT\n\n")
    assert "00:00:00.000 --> 00:00:01.000" in vtt
    assert "you &amp; &lt;me&gt;" in vtt


def test_flatten_stacks_overlapping_cues_without_overlap():
    a = ap.Cue(0.0, 4.0, "spine words", "S", 0.0)
    b = ap.Cue(2.0, 6.0, "counter words", "C", 2.0)
    flat = ap.flatten([a, b])
    assert [(c.start, c.end) for c in flat] == [(0.0, 2.0), (2.0, 4.0), (4.0, 6.0)]
    assert "spine words" in flat[1].body and "counter words" in flat[1].body
    assert flat[1].body.index("spine words") < flat[1].body.index("counter words")
    for earlier, later in zip(flat, flat[1:], strict=False):
        assert earlier.end <= later.start


def test_flatten_drops_gaps_and_merges_identical_neighbours():
    a = ap.Cue(0.0, 1.0, "x", "S", 0.0)
    b = ap.Cue(3.0, 4.0, "y", "S", 3.0)
    flat = ap.flatten([a, b])
    assert [(c.start, c.end) for c in flat] == [(0.0, 1.0), (3.0, 4.0)]


# --------------------------------------------------------------------------- ticks


def test_tick_onsets_only_for_lines_that_start_inside_the_window():
    tracks = ap.build_tracks(_result(), window=(6.0, 9.5))
    onsets = ap.tick_onsets(tracks, "spine")
    assert onsets == [pytest.approx(1.5)]  # "Free your mind" began before the window
    assert ap.tick_onsets(tracks, "counterpoint") == [pytest.approx(2.0)]
    both = ap.tick_onsets(tracks, "all")
    assert sorted(both) == [pytest.approx(1.5), pytest.approx(2.0)]
    assert ap.tick_onsets(tracks, "none") == []


def test_tick_onsets_refuses_an_unknown_strand():
    with pytest.raises(ap.PreviewError, match="tick"):
        ap.tick_onsets(ap.build_tracks(_result()), "Dianne")


def test_click_track_has_clicks_where_asked_and_silence_elsewhere(tmp_path):
    path = ap.write_click_track(tmp_path / "c.wav", [0.5, 1.5], duration=2.0, rate=8000)
    with wave.open(str(path)) as wf:
        assert wf.getnframes() == 16000
        assert wf.getnchannels() == 1
        frames = wf.readframes(wf.getnframes())
    samples = memoryview(frames).cast("h")
    assert max(abs(s) for s in samples[4000:4100]) > 1000
    assert max(abs(s) for s in samples[12000:12100]) > 1000
    assert max(abs(s) for s in samples[6000:11000]) == 0


# --------------------------------------------------------------------------- ffmpeg argv


def test_mp4_argv_uses_soft_mov_text_tracks_and_no_burn_in(tmp_path):
    subs = [(tmp_path / "all.srt", "All voices"), (tmp_path / "spine.srt", "Spine")]
    argv = ap.mp4_argv(tmp_path / "a.wav", subs, tmp_path / "o.mp4",
                       start=128.0, duration=37.0)
    joined = " ".join(argv)
    assert argv[0] == "ffmpeg"
    assert "drawtext" not in joined and "subtitles=" not in joined and "ass=" not in joined
    assert argv[argv.index("-c:s") + 1] == "mov_text"
    assert argv.count("-map") == 4  # video, audio, two subtitle tracks
    assert "title=All voices" in argv and "title=Spine" in argv
    assert argv[argv.index("-disposition:s:0") + 1] == "default"
    assert argv[argv.index("-disposition:s:1") + 1] == "0"
    assert argv[argv.index("-ss") + 1] == "128.000"
    assert argv[argv.index("-t") + 1] == "37.000"
    assert argv[-1] == str(tmp_path / "o.mp4")


def test_tick_argv_mixes_clicks_over_the_window(tmp_path):
    argv = ap.tick_argv(tmp_path / "a.wav", tmp_path / "c.wav", tmp_path / "t.wav",
                        start=10.0, duration=5.0)
    assert "amix=inputs=2:duration=first:normalize=0" in " ".join(argv)
    assert argv[argv.index("-ss") + 1] == "10.000"


# --------------------------------------------------------------------------- alignment JSON


def test_alignment_json_round_trips_counterpoint(tmp_path):
    path = tmp_path / "al.json"
    ap.save_alignment(_result(), path)
    back = ap.load_alignment(path)
    assert isinstance(back, CounterpointAlignmentResult)
    assert back.segments == _result().segments
    assert back.concurrent_segments == _result().concurrent_segments


def test_alignment_json_reads_a_run_evidence_file_as_spine_only(tmp_path):
    path = tmp_path / "alignment.json"
    path.write_text(json.dumps({"track_duration": 5.0, "segments": [
        {"index": 0, "text": "hi there", "start": 1.0, "end": 2.0, "characters": ["Dianne"],
         "words": [{"word": "hi", "start": 1.0, "end": 1.5, "probability": None},
                   {"word": "there", "start": 1.5, "end": 2.0, "probability": 0.9}]}]}))
    back = ap.load_alignment(path)
    assert type(back) is AlignmentResult
    assert back.segments[0].words[1] == WordTiming("there", 1.5, 2.0)


def test_alignment_json_refuses_garbage(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{not json")
    with pytest.raises(ap.PreviewError):
        ap.load_alignment(path)
    path.write_text(json.dumps({"segments": [{"text": "no times"}]}))
    with pytest.raises(ap.PreviewError, match="segment 0"):
        ap.load_alignment(path)


# --------------------------------------------------------------------------- aligning


def _raw_for_anchors_fixture():
    """A stable-ts-shaped result for the anchors fixture's spine (the text stable-ts sees)."""
    lines = [("A line before the block", 0.0, 3.0), ("Free your mind", 4.0, 6.0),
             ("while there's time", 6.0, 8.0), ("Free your head", 8.0, 10.0),
             ("Don't be led", 10.0, 12.0)]
    segments = []
    for text, start, end in lines:
        words = text.split()
        step = (end - start) / len(words)
        segments.append(SimpleNamespace(text=text, start=start, end=end, words=[
            SimpleNamespace(word=" " + w, start=start + i * step, end=start + (i + 1) * step,
                            probability=0.9) for i, w in enumerate(words)]))
    return SimpleNamespace(segments=segments, language="en")


def test_align_placements_aligns_once_and_places_both_ways(tmp_path):
    audio = write_silent_wav(tmp_path / "vocals.wav", seconds=30.0)
    model = MagicMock()
    model.align.return_value = _raw_for_anchors_fixture()
    results = ap.align_placements(ANCHORS_FIXTURE, audio, ["Dianne", "Marcus"], "Dianne",
                                  placements=("proportional", "anchored"), model=model)
    assert model.align.call_count == 1
    prop, anch = results["proportional"], results["anchored"]
    assert {s.placement for s in prop.concurrent_segments} == {"proportional"}
    assert {s.placement for s in anch.concurrent_segments} == {"anchored"}
    assert prop.segments == anch.segments
    starts = [[s.start for s in r.concurrent_segments] for r in (prop, anch)]
    assert starts[0] != starts[1]


def test_align_placements_without_anchors_refuses_anchored(tmp_path):
    lyrics = tmp_path / "plain.txt"
    lyrics.write_text(ANCHORS_FIXTURE.read_text().replace('@on Marcus "con|[fess]|ion"', "")
                      .replace('@on Marcus "said"', "").replace('@on Marcus "de|[press]|ion"', ""))
    audio = write_silent_wav(tmp_path / "vocals.wav", seconds=30.0)
    model = MagicMock()
    model.align.return_value = _raw_for_anchors_fixture()
    with pytest.raises(ap.PreviewError, match="no @on anchors"):
        ap.align_placements(lyrics, audio, ["Dianne", "Marcus"], "Dianne",
                            placements=("anchored",), model=model)


# --------------------------------------------------------------------------- main


def test_main_from_saved_alignment_writes_every_file(tmp_path):
    al = tmp_path / "al.json"
    ap.save_alignment(_result(), al)
    audio = write_silent_wav(tmp_path / "master.wav", seconds=12.0)
    out = tmp_path / "out"
    runner = _Recorder()
    code = ap.main(["--alignment", str(al), "--audio", str(audio), "--out", str(out),
                    "--name", "duet", "--window", "0:05-0:10", "--words"], runner=runner)
    assert code == 0
    names = sorted(p.name for p in out.iterdir())
    for expected in ("duet.srt", "duet.vtt", "duet.spine.srt", "duet.spine.vtt",
                     "duet.counterpoint-1.srt", "duet.counterpoint-1.vtt",
                     "duet.words.srt", "duet.words.vtt", "duet.mp4", "duet.tick.wav"):
        assert expected in names
    mp4_call = next(c for c in runner.calls if c[-1].endswith("duet.mp4"))
    titles = [a for a in mp4_call if a.startswith("title=")]
    assert titles == ["title=All voices", "title=Spine",
                      "title=Counterpoint 1: Marcus (anchored)", "title=Words"]
    tick_call = next(c for c in runner.calls if c[-1].endswith("duet.tick.wav"))
    assert tick_call[tick_call.index("-ss") + 1] == "5.000"
    combined = (out / "duet.srt").read_text()
    assert "Marcus (anchored, 3 anchors)" in combined and "Dianne & Marcus (spine)" in combined


def test_main_aligns_both_placements_with_an_injected_model(tmp_path):
    audio = write_silent_wav(tmp_path / "master.wav", seconds=30.0)
    model = MagicMock()
    model.align.return_value = _raw_for_anchors_fixture()
    out = tmp_path / "out"
    runner = _Recorder()
    code = ap.main(["--lyrics", str(ANCHORS_FIXTURE), "--audio", str(audio),
                    "--singers", "Dianne,Marcus", "--out", str(out), "--name", "p",
                    "--placement", "both", "--tick", "none"], runner=runner, model=model)
    assert code == 0
    assert model.align.call_count == 1
    names = {p.name for p in out.iterdir()}
    assert {"p-proportional.mp4", "p-anchored.mp4", "p-proportional.srt", "p-anchored.srt",
            "p-proportional.alignment.json", "p-anchored.alignment.json"} <= names
    assert not any(n.endswith("tick.wav") for n in names)
    assert "(proportional)" in (out / "p-proportional.srt").read_text()
    assert "(anchored, " in (out / "p-anchored.srt").read_text()


def test_main_refuses_a_saved_alignment_with_a_placement(tmp_path, capsys):
    al = tmp_path / "al.json"
    ap.save_alignment(_result(), al)
    audio = write_silent_wav(tmp_path / "master.wav", seconds=12.0)
    code = ap.main(["--alignment", str(al), "--audio", str(audio), "--out", str(tmp_path),
                    "--placement", "both"], runner=_Recorder())
    assert code == 2
    assert "--placement" in capsys.readouterr().err


def test_main_needs_lyrics_or_alignment(tmp_path, capsys):
    audio = write_silent_wav(tmp_path / "master.wav", seconds=12.0)
    assert ap.main(["--audio", str(audio), "--out", str(tmp_path)], runner=_Recorder()) == 2
    assert ap.main(["--lyrics", str(ANCHORS_FIXTURE), "--audio", str(audio),
                    "--out", str(tmp_path)], runner=_Recorder()) == 2
    assert "--singers" in capsys.readouterr().err


def test_main_reports_a_failing_ffmpeg(tmp_path, capsys):
    al = tmp_path / "al.json"
    ap.save_alignment(_result(), al)
    audio = write_silent_wav(tmp_path / "master.wav", seconds=12.0)

    def failing(argv):
        return subprocess.CompletedProcess(argv, 1, b"", b"Unknown encoder 'libx264'")

    code = ap.main(["--alignment", str(al), "--audio", str(audio), "--out", str(tmp_path)],
                   runner=failing)
    assert code == 1
    assert "libx264" in capsys.readouterr().err


def test_main_refuses_a_bad_window(tmp_path, capsys):
    al = tmp_path / "al.json"
    ap.save_alignment(_result(), al)
    audio = write_silent_wav(tmp_path / "master.wav", seconds=12.0)
    code = ap.main(["--alignment", str(al), "--audio", str(audio), "--out", str(tmp_path),
                    "--window", "nonsense"], runner=_Recorder())
    assert code == 2
    assert "window" in capsys.readouterr().err


@pytest.mark.integration
@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                    reason="needs ffmpeg and ffprobe")
def test_real_ffmpeg_mp4_carries_soft_subtitle_streams(tmp_path):
    al = tmp_path / "al.json"
    ap.save_alignment(_result(), al)
    audio = write_silent_wav(tmp_path / "master.wav", seconds=12.0)
    out = tmp_path / "out"
    assert ap.main(["--alignment", str(al), "--audio", str(audio), "--out", str(out),
                    "--name", "d", "--window", "4-10", "--words"]) == 0
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name",
         "-of", "json", str(out / "d.mp4")], capture_output=True, check=True, text=True)
    streams = json.loads(probe.stdout)["streams"]
    subs = [s for s in streams if s["codec_type"] == "subtitle"]
    assert [s["codec_name"] for s in subs] == ["mov_text"] * 4
    with wave.open(str(out / "d.tick.wav")) as wf:
        assert abs(wf.getnframes() / wf.getframerate() - 6.0) < 0.1


def test_refine_spine_onsets_flag_reaches_align(tmp_path, monkeypatch):
    """#129: the preview must be able to show the same alignment a run with
    refine_spine_onsets = true would produce; off unless asked."""
    audio = write_silent_wav(tmp_path / "master.wav", seconds=30.0)
    seen: list[bool] = []
    real = ap.alignment.align

    def spy(*args, **kwargs):
        seen.append(kwargs.get("refine_spine_onsets", False))
        return real(*args, **{k: v for k, v in kwargs.items() if k != "refine_spine_onsets"})

    monkeypatch.setattr(ap.alignment, "align", spy)
    for extra, expected in (([], False), (["--refine-spine-onsets"], True)):
        seen.clear()
        model = MagicMock()
        model.align.return_value = _raw_for_anchors_fixture()
        code = ap.main(["--lyrics", str(ANCHORS_FIXTURE), "--audio", str(audio),
                        "--singers", "Dianne,Marcus", "--out", str(tmp_path / f"o{expected}"),
                        "--placement", "proportional", "--tick", "none", *extra],
                       runner=_Recorder(), model=model)
        assert code == 0
        assert seen == [expected]


def test_align_placements_can_place_call_and_response(tmp_path):
    lyrics = tmp_path / "plain.txt"
    lyrics.write_text(ANCHORS_FIXTURE.read_text().replace('@on Marcus "con|[fess]|ion"', "")
                      .replace('@on Marcus "said"', "").replace('@on Marcus "de|[press]|ion"', ""))
    audio = write_silent_wav(tmp_path / "vocals.wav", seconds=30.0)
    model = MagicMock()
    model.align.return_value = _raw_for_anchors_fixture()
    results = ap.align_placements(lyrics, audio, ["Dianne", "Marcus"], "Dianne",
                                  placements=("proportional", "call-and-response"), model=model)
    assert model.align.call_count == 1
    assert {s.placement for s in results["proportional"].concurrent_segments} == {"proportional"}
    assert {s.placement for s in results["call-and-response"].concurrent_segments} == {
        "call-and-response"}


def test_main_writes_a_call_and_response_preview(tmp_path):
    lyrics = tmp_path / "plain.txt"
    lyrics.write_text(ANCHORS_FIXTURE.read_text().replace('@on Marcus "con|[fess]|ion"', "")
                      .replace('@on Marcus "said"', "").replace('@on Marcus "de|[press]|ion"', ""))
    audio = write_silent_wav(tmp_path / "master.wav", seconds=30.0)
    model = MagicMock()
    model.align.return_value = _raw_for_anchors_fixture()
    code = ap.main(["--lyrics", str(lyrics), "--audio", str(audio),
                    "--singers", "Dianne,Marcus", "--out", str(tmp_path / "o"),
                    "--placement", "call-and-response", "--tick", "none"],
                   runner=_Recorder(), model=model)
    assert code == 0
    assert "call-and-response" in (tmp_path / "o" / "preview.counterpoint-1.srt").read_text()
