"""speechplan: synthesized sentences packed into chunks that are nearly full of speech (#110).

The layout #107 shipped padded short lines out to the 124-frame floor and was graded "much
worse" than ordinary slicing, likely because the mouth runs on into the silence (#103). The
layout that replaces it fills every chunk instead: whole sentences, a choice among several
takes, pauses widened, then the chunk slowed by at most 10 %. A viewer graded that "perfect".
"""

from __future__ import annotations

import array
import json
import math
import subprocess
import wave
from pathlib import Path

import pytest

from music_video_maker import speechplan as sp
from music_video_maker.timelines import build_segments

RATE = 24000


def _toml_loads(text: str) -> dict:
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        import tomli as tomllib
    return tomllib.loads(text)


# --------------------------------------------------------------------------- the pure layout


def _sentence(text: str, *durations: float, usable=None, section: str = "") -> sp.Sentence:
    usable = usable or [True] * len(durations)
    return sp.Sentence(
        text=text,
        takes=tuple(sp.Take(Path(f"{text[:4]}_{i}.wav"), d, ok)
                    for i, (d, ok) in enumerate(zip(durations, usable, strict=True))),
        section=section,
    )


def _all_placements(layout: sp.Layout):
    return [p for c in layout.chunks for p in c.placements]


def test_every_sentence_is_placed_once_whole_and_in_order():
    sentences = [_sentence(f"sentence {i}", 2.3) for i in range(6)]
    layout = sp.layout(sentences)
    assert [p.sentence for p in _all_placements(layout)] == list(range(6))


def test_every_chunk_opens_on_its_first_word_at_the_lead():
    layout = sp.layout([_sentence(f"s{i}", 2.4) for i in range(4)])
    for chunk in layout.chunks:
        assert chunk.placements[0].start == pytest.approx(sp.LEAD)
        assert sp.LEAD <= 0.15


def test_chunks_are_nearly_full_or_say_they_are_not():
    layout = sp.layout([_sentence(f"s{i}", d) for i, d in enumerate((2.4, 2.5, 1.1, 4.9, 2.6))])
    for chunk in layout.chunks:
        assert chunk.frames in sp.CHUNK_FRAMES
        assert chunk.trailing <= sp.MAX_TRAILING + 1e-9 or chunk.underfilled
        assert sp.MIN_TEMPO <= chunk.tempo <= 1.0
        assert sp.GAP_MIN - 1e-9 <= chunk.gap <= sp.GAP_MAX + 1e-9 or len(chunk.placements) == 1


def test_the_chunk_adds_up_exactly():
    layout = sp.layout([_sentence("a", 2.4), _sentence("b", 2.3)])
    for chunk in layout.chunks:
        speech = sum(layout.sentences[p.sentence].takes[p.take].duration / chunk.tempo
                     for p in chunk.placements)
        total = sp.LEAD + speech + chunk.gap * (len(chunk.placements) - 1) + chunk.trailing
        assert total == pytest.approx(chunk.frames / 24)
        assert chunk.speech_end == pytest.approx(chunk.frames / 24 - chunk.trailing)
        assert chunk.cut_at == pytest.approx(chunk.speech_end - sp.CUT_BEFORE_END)


def test_a_usable_take_is_preferred_over_a_flagged_one_that_fits_better():
    # take 0 fills a 124 chunk almost perfectly but was flagged by the caller's ASR check
    s = _sentence("flagged fits", 4.95, 4.30, usable=[False, True])
    (chunk,) = sp.layout([s]).chunks
    assert chunk.placements[0].take == 1


def test_the_best_filling_take_wins_among_usable_ones():
    s = _sentence("several takes", 3.1, 4.9, 4.2)
    (chunk,) = sp.layout([s]).chunks
    assert chunk.placements[0].take == 1


def test_a_lone_short_sentence_is_laid_out_underfilled_and_named():
    layout = sp.layout([_sentence("Yes.", 0.6)])
    (chunk,) = layout.chunks
    assert chunk.underfilled
    assert layout.wants_more_takes == (0,)


def test_a_sentence_too_long_for_any_chunk_is_refused_by_name():
    with pytest.raises(sp.SpeechPlanError, match="far too long"):
        sp.layout([_sentence("short", 2.0), _sentence("far too long a sentence", 6.0)])


def test_crossing_a_section_costs_something():
    together = sp.layout([_sentence("a", 2.3, section="x"), _sentence("b", 2.3, section="x")])
    apart = sp.layout([_sentence("a", 2.3, section="x"), _sentence("b", 2.3, section="y")])
    assert len(together.chunks) == 1
    assert apart.cost > together.cost


# --------------------------------------------------------------------------- audio and the run dir


def _tone(seconds: float, *, lead: float = 0.0, tail: float = 0.0) -> array.array:
    out = array.array("h", bytes(2 * round(lead * RATE)))
    out.extend(int(12000 * math.sin(2 * math.pi * 220 * i / RATE)) or 1000
               for i in range(round(seconds * RATE)))
    out.extend(array.array("h", bytes(2 * round(tail * RATE))))
    return out


def _wav(path: Path, samples: array.array) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(RATE)
        handle.writeframes(samples.tobytes())
    return path


def _seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as handle:
        return handle.getnframes() / handle.getframerate()


def _sentences_file(tmp_path: Path) -> Path:
    # Each take carries 0.15 s of engine lead-in silence (XTTS adds 0.1-0.2 s), trimmed off.
    _wav(tmp_path / "takes" / "a0.wav", _tone(2.40, lead=0.15, tail=0.2))
    _wav(tmp_path / "takes" / "b0.wav", _tone(2.30, lead=0.15, tail=0.2))
    _wav(tmp_path / "takes" / "c0.wav", _tone(4.20, lead=0.15))
    _wav(tmp_path / "takes" / "c1.wav", _tone(4.95, lead=0.15))
    data = [
        {"text": "We open at dawn.", "takes": [{"audio": "takes/a0.wav"}]},
        {"text": "Which dawn?", "takes": [{"audio": "takes/b0.wav"}]},
        {"text": "The one after tonight, obviously.", "section": "two",
         "takes": [{"audio": "takes/c0.wav"}, {"audio": "takes/c1.wav", "usable": True}]},
    ]
    f = tmp_path / "sentences.json"
    f.write_text(json.dumps(data))
    return f


def test_loading_trims_each_takes_leading_and_trailing_silence(tmp_path: Path):
    sentences = sp.load_sentences(_sentences_file(tmp_path))
    assert sentences[0].takes[0].duration == pytest.approx(2.40, abs=0.01)
    assert sentences[2].section == "two"
    assert [t.usable for t in sentences[2].takes] == [True, True]


def test_the_old_one_clip_per_line_format_still_loads(tmp_path: Path):
    _wav(tmp_path / "x.wav", _tone(1.0))
    f = tmp_path / "lines.json"
    f.write_text(json.dumps([{"text": "Hello.", "audio": "x.wav"}]))
    (s,) = sp.load_sentences(f)
    assert len(s.takes) == 1


def test_write_run_produces_one_exact_length_segment_per_chunk(tmp_path: Path):
    sentences = sp.load_sentences(_sentences_file(tmp_path))
    layout = sp.layout(sentences)
    out = tmp_path / "run"
    sp.write_run(layout, out, runner=None)
    report = json.loads((out / "layout.json").read_text())
    assert len(report["chunks"]) == len(layout.chunks)
    for i, chunk in enumerate(layout.chunks):
        wav = out / "segments" / f"chunk_{i:02d}.wav"
        assert _seconds(wav) == pytest.approx(chunk.frames / 24, abs=1 / RATE)
        text = (out / "segments" / f"chunk_{i:02d}.txt").read_text()
        for p in chunk.placements:
            assert sentences[p.sentence].text in text
        assert report["chunks"][i]["cut_at"] == pytest.approx(chunk.cut_at)
    tables = _toml_loads((out / "segments.toml").read_text())["segment"]
    segments = build_segments(tables, resolve=lambda v: out / v)
    assert [s.frames for s in segments] == [c.frames for c in layout.chunks]
    assert all(s.position == "after" for s in segments)


def test_a_slowed_chunk_is_stretched_by_ffmpeg_atempo(tmp_path: Path):
    calls: list[list[str]] = []

    def runner(args):
        calls.append(list(args))
        src, dst = args[args.index("-i") + 1], args[-1]
        # stand-in: write the input back out 1/tempo longer in samples
        tempo = float(args[args.index("-filter:a") + 1].split("=")[1])
        with wave.open(src, "rb") as h:
            frames = h.readframes(h.getnframes())
        samples = array.array("h", frames)
        stretched = array.array("h", (samples[int(i * tempo)]
                                      for i in range(int(len(samples) / tempo))))
        _wav(Path(dst), stretched)
        return subprocess.CompletedProcess(args, 0, b"", b"")

    _wav(tmp_path / "t" / "long.wav", _tone(4.55))
    s = sp.Sentence("A slightly short sentence.",
                    (sp.Take(tmp_path / "t" / "long.wav", 4.55, True),))
    layout = sp.layout([s])
    (chunk,) = layout.chunks
    assert chunk.tempo < 1.0
    sp.write_run(layout, tmp_path / "run", runner=runner)
    assert calls and "atempo" in calls[0][calls[0].index("-filter:a") + 1]
    assert _seconds(tmp_path / "run" / "segments" / "chunk_00.wav") == pytest.approx(
        chunk.frames / 24, abs=1 / RATE)


def _copying_runner(args):
    import shutil

    shutil.copy(args[args.index("-i") + 1], args[-1])
    return subprocess.CompletedProcess(args, 0, b"", b"")


def test_cli_writes_the_run_and_names_lines_that_want_takes(tmp_path: Path, caplog,
                                                            monkeypatch):
    monkeypatch.setattr(sp, "_default_runner", _copying_runner)
    _wav(tmp_path / "y.wav", _tone(0.6))
    f = tmp_path / "s.json"
    f.write_text(json.dumps([{"text": "Yes.", "takes": [{"audio": "y.wav"}]}]))
    with caplog.at_level("WARNING"):
        assert sp.main([str(f), "--out-dir", str(tmp_path / "run")]) == 0
    assert (tmp_path / "run" / "segments.toml").is_file()
    assert "Yes." in caplog.text and "more takes" in caplog.text


def test_cli_refuses_a_sentence_no_chunk_holds(tmp_path: Path):
    _wav(tmp_path / "z.wav", _tone(6.5))
    f = tmp_path / "s.json"
    f.write_text(json.dumps([{"text": "Too long.", "takes": [{"audio": "z.wav"}]}]))
    assert sp.main([str(f), "--out-dir", str(tmp_path / "run")]) == 1
