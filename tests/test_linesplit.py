"""Tests for splitting a finished spoken line at its pauses so each piece fits a shot.

A shot holds at most H3's trained 362 frames less the tail, so a longer line is refused at
render time. The pure parts (reading ffmpeg's ``silencedetect`` report, choosing the cuts) run
without ffmpeg; the ffmpeg calls go through an injected runner and are checked by argument list.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from music_video_maker import linesplit as ls

# --------------------------------------------------------------------------- reading ffmpeg

REPORT = """\
Input #0, wav, from 'line.wav':
  Duration: 00:00:21.50, bitrate: 768 kb/s
[silencedetect @ 0x1] silence_start: -0.0013
[silencedetect @ 0x1] silence_end: 0.5 | silence_duration: 0.5013
[silencedetect @ 0x1] silence_start: 9.8
[silencedetect @ 0x1] silence_end: 10.4 | silence_duration: 0.6
size=N/A time=00:00:21.50 bitrate=N/A
[silencedetect @ 0x1] silence_start: 21.1
"""


def test_the_report_gives_the_length_and_every_silence():
    duration, silences = ls.parse_silencedetect(REPORT)
    assert duration == pytest.approx(21.5)
    # a start just before zero is clamped; a silence running to the end is closed there
    assert silences == [(0.0, 0.5), (9.8, 10.4), (21.1, 21.5)]


def test_a_report_with_no_duration_is_refused():
    with pytest.raises(ls.LineSplitError, match="length"):
        ls.parse_silencedetect("nothing useful")


# --------------------------------------------------------------------------- choosing cuts


def _spans(pieces):
    return [(round(a, 2), round(b, 2)) for a, b in pieces]


def test_a_line_that_fits_is_one_piece_with_its_ends_trimmed():
    pieces = ls.choose_pieces(10.0, [(0.0, 0.5), (9.0, 10.0)], max_seconds=14.5)
    assert _spans(pieces) == [(0.42, 9.08)]


def test_the_pause_nearest_the_middle_is_the_one_cut():
    silences = [(4.0, 4.5), (9.8, 10.4), (16.0, 16.5)]
    pieces = ls.choose_pieces(20.0, silences, max_seconds=14.5)
    assert _spans(pieces) == [(0.0, 9.88), (10.32, 20.0)]


def test_a_pause_too_short_to_cut_at_is_passed_over():
    silences = [(9.9, 10.0), (12.0, 12.6)]
    pieces = ls.choose_pieces(20.0, silences, max_seconds=14.5, min_pause=0.25)
    assert _spans(pieces) == [(0.0, 12.08), (12.52, 20.0)]


def test_a_cut_never_leaves_a_rest_that_needs_an_extra_piece():
    # The pause nearest the middle (15 s) would leave 17 s with no pause in it.
    silences = [(13.0, 13.5), (15.0, 15.5)]
    pieces = ls.choose_pieces(27.0, silences, max_seconds=14.5)
    assert len(pieces) == 2 and _spans(pieces)[1][0] == pytest.approx(13.42)


def test_a_long_line_takes_as_few_pieces_as_will_fit():
    silences = [(t, t + 0.4) for t in (5.0, 10.0, 15.0, 20.0, 25.0)]
    pieces = ls.choose_pieces(30.0, silences, max_seconds=14.5)
    assert len(pieces) == 3
    assert all(b - a <= 14.5 for a, b in pieces)


def test_a_stretch_with_no_pause_where_one_is_needed_is_named():
    with pytest.raises(ls.LineSplitError, match=r"0\.00 s and 18\.00 s"):
        ls.choose_pieces(30.0, [(18.0, 18.5)], max_seconds=14.5)


def test_a_silent_file_is_refused():
    with pytest.raises(ls.LineSplitError, match="no speech"):
        ls.choose_pieces(3.0, [(0.0, 3.0)], max_seconds=14.5)


# --------------------------------------------------------------------------- the ffmpeg calls


class Runner:
    def __init__(self, report: str = REPORT, returncode: int = 0, fail_writes: bool = False):
        self.calls: list[list[str]] = []
        self.report, self.returncode, self.fail_writes = report, returncode, fail_writes

    def __call__(self, args):
        self.calls.append(list(args))
        if "null" in args:
            return subprocess.CompletedProcess(args, self.returncode, b"", self.report.encode())
        if self.fail_writes and len(self.calls) > 2:
            return subprocess.CompletedProcess(args, 1, b"", b"disk full")
        Path(args[-1]).write_bytes(b"wav")
        return subprocess.CompletedProcess(args, 0, b"", b"")


@pytest.fixture
def line(tmp_path: Path) -> Path:
    path = tmp_path / "line.wav"
    path.write_bytes(b"wav")
    return path


def _main(line: Path, runner: Runner, ids: str = "s1,s2", *extra: str) -> int:
    return ls.main([str(line), "--out-dir", str(line.parent / "out"), "--ids", ids, *extra],
                   runner=runner)


def test_the_pauses_are_found_with_silencedetect(line):
    runner = Runner()
    _main(line, runner, "s1,s2", "--noise-db", "-40")
    probe = runner.calls[0]
    assert probe[0] == "ffmpeg" and probe[probe.index("-i") + 1] == str(line)
    assert probe[probe.index("-af") + 1] == "silencedetect=noise=-40dB:d=0.08"
    assert probe[-3:] == ["-f", "null", "-"]


def test_each_piece_is_written_as_mono_48k_pcm_and_reported(line, capsys):
    runner = Runner()
    assert _main(line, runner) == 0
    first = runner.calls[1]
    assert first[first.index("-af") + 1] == "atrim=start=0.420:end=9.880,asetpts=PTS-STARTPTS"
    assert first[first.index("-ac") + 1] == "1" and first[first.index("-ar") + 1] == "48000"
    assert first[first.index("-c:a") + 1] == "pcm_s16le"
    out = line.parent / "out"
    assert sorted(p.name for p in out.iterdir()) == ["s1.wav", "s2.wav"]
    assert capsys.readouterr().out.splitlines() == [
        "s1  start 0.42  end 9.88  seconds 9.46",
        "s2  start 10.32  end 21.18  seconds 10.86",
    ]


@pytest.mark.parametrize("ids", ["s1", "s1,s2,s3"])
def test_the_wrong_number_of_ids_writes_nothing(line, capsys, ids):
    runner = Runner()
    assert _main(line, runner, ids) == 2
    assert "needs 2 piece(s)" in capsys.readouterr().err
    assert len(runner.calls) == 1 and not (line.parent / "out").exists()


def test_an_unreadable_input_is_refused(line, capsys):
    assert _main(line, Runner(returncode=1, report="Invalid data")) == 2
    assert "cannot read" in capsys.readouterr().err
    assert not (line.parent / "out").exists()


def test_a_missing_input_is_refused_before_ffmpeg(tmp_path, capsys):
    runner = Runner()
    assert _main(tmp_path / "nope.wav", runner) == 2
    assert runner.calls == []


def test_a_write_that_fails_leaves_no_piece_behind(line, capsys):
    assert _main(line, Runner(fail_writes=True)) == 2
    assert "disk full" in capsys.readouterr().err
    assert list((line.parent / "out").iterdir()) == []


@pytest.mark.parametrize("ids", ["s1,s1", "s1,", "s1,../s2"])
def test_ids_that_are_not_distinct_file_names_are_refused(line, ids):
    runner = Runner()
    assert _main(line, runner, ids) == 2
    assert runner.calls == []


def test_a_piece_may_not_overwrite_the_line_it_is_cut_from(tmp_path, capsys):
    source = tmp_path / "s1.wav"
    source.write_bytes(b"original")
    code = ls.main([str(source), "--out-dir", str(tmp_path), "--ids", "s1,s2"], runner=Runner())
    assert code == 2 and source.read_bytes() == b"original"


@pytest.mark.parametrize("flag", ["--max-seconds", "--min-pause"])
def test_a_length_that_is_not_positive_is_refused(line, flag):
    assert _main(line, Runner(), "s1,s2", flag, "0") == 2
