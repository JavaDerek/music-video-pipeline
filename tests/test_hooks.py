"""Hook finder: distinct, beat-aligned 9:16 short-form clips from a song (#114).

Everything here runs offline on synthetic audio: a click track with a known tempo and accented
downbeats, a known loud passage, and a fake ffmpeg. The analysis is stdlib only, so these run in
CI without numpy.
"""

from __future__ import annotations

import array
import json
import math
import subprocess
import wave
from pathlib import Path

import pytest

from music_video_maker import hooks

RATE = 16000


def click_track(seconds: float, bpm: float, *, accent_every: int = 4,
                loud: tuple[float, float] | None = None) -> array.array:
    """Clicks on every beat, louder on each bar's first beat; a sustained tone under ``loud``."""
    out = array.array("h", [0] * int(seconds * RATE))
    period = 60.0 / bpm
    beat = 0
    t = 0.5
    while t < seconds - 0.05:
        amp = 20000 if beat % accent_every == 0 else 7000
        start = int(t * RATE)
        for i in range(int(0.03 * RATE)):
            if start + i < len(out):
                out[start + i] = int(amp * math.sin(2 * math.pi * 1000 * i / RATE)
                                     * (1 - i / (0.03 * RATE)))
        beat += 1
        t += period
    if loud:
        for i in range(int(loud[0] * RATE), int(loud[1] * RATE)):
            out[i] = max(-32767, min(32767, out[i] + int(6000 * math.sin(2 * math.pi * 220 * i
                                                                           / RATE))))
    return out


def write_wav(path: Path, samples: array.array) -> Path:
    with wave.open(str(path), "wb") as h:
        h.setnchannels(1)
        h.setsampwidth(2)
        h.setframerate(RATE)
        h.writeframes(samples.tobytes())
    return path


@pytest.fixture(scope="module")
def analysis() -> hooks.Analysis:
    return hooks.analyse(click_track(90.0, 120.0, loud=(40.0, 60.0)), RATE)


def test_the_tempo_is_found(analysis):
    assert analysis.bpm == pytest.approx(120.0, abs=2.0)


def test_beats_land_on_the_clicks(analysis):
    gaps = [b - a for a, b in zip(analysis.beats, analysis.beats[1:], strict=False)]
    assert sum(gaps) / len(gaps) == pytest.approx(0.5, abs=0.02)
    # every tracked beat is within one envelope frame of a real click (0.5 + k*0.5 s)
    assert all(abs((b - 0.5) / 0.5 - round((b - 0.5) / 0.5)) * 0.5 <= 0.03
               for b in analysis.beats[2:-2])


def test_downbeats_are_the_accented_clicks(analysis):
    # accented clicks are at 0.5 + 2k seconds
    assert all(abs(((d - 0.5) / 2.0) - round((d - 0.5) / 2.0)) * 2.0 <= 0.05
               for d in analysis.downbeats[1:-1])


def test_candidates_start_on_downbeats_and_run_whole_bars(analysis):
    cands = hooks.candidates(analysis)
    assert cands
    downbeats = set(round(d, 3) for d in analysis.downbeats)
    for c in cands:
        assert round(c.start, 3) in downbeats
        assert hooks.MIN_SECONDS <= c.end - c.start <= hooks.MAX_SECONDS
        assert c.bars in hooks.BAR_COUNTS


def test_the_picked_clips_are_distinct(analysis):
    picked = hooks.pick(hooks.candidates(analysis), count=6)
    for i, a in enumerate(picked):
        for b in picked[i + 1:]:
            overlap = max(0.0, min(a.end, b.end) - max(a.start, b.start))
            assert overlap <= hooks.MAX_OVERLAP * min(a.end - a.start, b.end - b.start) + 1e-6


def test_the_loud_passage_ranks_first(analysis):
    best = hooks.pick(hooks.candidates(analysis), count=1)[0]
    assert 36.0 <= best.start <= 44.0


def test_a_vocal_entry_in_the_first_two_seconds_counts(analysis):
    cands = hooks.candidates(analysis, vocal_onsets=[analysis.downbeats[5] + 0.4])
    with_vocal = [c for c in cands if c.features["vocal_entry"]]
    assert with_vocal and all(c.start == analysis.downbeats[5] for c in with_vocal)


def test_every_score_is_explained_by_its_features(analysis):
    for c in hooks.candidates(analysis):
        expected = sum(hooks.WEIGHTS[k] * c.features[k] for k in hooks.WEIGHTS)
        assert c.score == pytest.approx(expected)


def test_audio_only_render_is_9_16_with_a_waveform_and_normalised_audio():
    args = hooks.render_args(Path("song.wav"), Path("out.mp4"), start=12.0, end=30.0,
                             video=None, art=Path("art.png"))
    graph = args[args.index("-filter_complex") + 1]
    assert "1080:1920" in graph and "showwaves" in graph and "loudnorm=I=-14" in graph
    assert args[args.index("-ss") + 1] == "12.000" and "18.000" in args


def test_video_render_crops_the_centre_to_9_16():
    args = hooks.render_args(Path("song.wav"), Path("o.mp4"), start=1.0, end=16.0,
                             video=Path("v.mp4"), art=None)
    graph = args[args.index("-filter_complex") + 1]
    assert "crop=ih*9/16:ih" in graph and "showwaves" not in graph


def test_clip_ids_are_stable_and_distinct():
    a = hooks.clip_id("abc", 12.0, 30.0)
    assert a == hooks.clip_id("abc", 12.0, 30.0) and a != hooks.clip_id("abc", 12.5, 30.0)


def test_cli_writes_clips_and_a_manifest(tmp_path: Path, monkeypatch):
    song = write_wav(tmp_path / "song.wav", click_track(60.0, 120.0, loud=(20.0, 35.0)))
    rendered: list[list[str]] = []

    def runner(args):
        args = list(args)
        if "-f" in args and "s16le" in args or args[-1].endswith("mono16k.wav"):
            # the decode: hand back the song itself (already mono 16 kHz)
            Path(args[-1]).write_bytes(song.read_bytes())
        else:
            rendered.append(args)
            Path(args[-1]).write_bytes(b"mp4")
        return subprocess.CompletedProcess(args, 0, b"", b"")

    monkeypatch.setattr(hooks, "_default_runner", runner)
    assert hooks.main([str(song), "--out-dir", str(tmp_path / "out"), "--count", "3"]) == 0
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert manifest["bpm"] == pytest.approx(120.0, abs=2.0)
    assert len(manifest["clips"]) == len(rendered) <= 3
    for clip in manifest["clips"]:
        assert (tmp_path / "out" / clip["file"]).is_file()
        assert set(clip["features"]) == set(hooks.WEIGHTS)


def test_the_songs_opening_does_not_rise_out_of_the_silence_before_it(analysis):
    first = [c for c in hooks.candidates(analysis) if c.start < hooks.HOOK_SECONDS]
    assert first and all(c.features["rise"] == 0.0 for c in first)
