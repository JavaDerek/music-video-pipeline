"""Face size and position at every join (#118).

**General form: when consecutive shots carry the same figure in the same pose, every cut reads
as the figure jumping in size and position for no reason.** A singer looked straight at the
camera through one passage on the hosted backend, and each cut jumped ~100 px of 1280 and
16-20 % in size. A hand-normalised stop-gap took that to ~6 px and ~5 %, which is YuNet's own
landmark noise at that face size. This instrument measures the jump at every join.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

import pytest

from music_video_maker import joinjump as jj


def box(cx, cy, h, w=1280, fh=720):
    return jj.FaceBox(cx=cx, cy=cy, width=h * 0.8, height=h, frame_width=w, frame_height=fh)


def test_a_steady_cut_is_within_landmark_noise():
    j = jj.judge(box(640, 300, 200), box(646, 302, 210))
    assert j.verdict == "steady"
    assert j.shift == pytest.approx(((6 ** 2 + 2 ** 2) ** 0.5) / 1280)
    assert j.size_change == pytest.approx(10 / 210)


def test_the_measured_jump_is_flagged_on_either_axis():
    assert jj.judge(box(640, 300, 200), box(740, 300, 200)).verdict == "jump"   # 100 px
    assert jj.judge(box(640, 300, 200), box(640, 300, 240)).verdict == "jump"   # 17 % size


def test_a_cut_without_a_face_on_both_sides_is_not_judged():
    assert jj.judge(None, box(640, 300, 200)).verdict == "no_face"
    assert jj.judge(box(640, 300, 200), None).verdict == "no_face"


def test_thresholds_are_parameters():
    a, b = box(640, 300, 200), box(700, 300, 200)
    assert jj.judge(a, b).verdict == "jump"
    assert jj.judge(a, b, shift_limit=0.05).verdict == "steady"


def _chunks(tmp_path: Path, n: int) -> Path:
    d = tmp_path / "chunks"
    d.mkdir()
    for i in range(n):
        (d / f"chunk_{i:04d}.mp4").write_bytes(b"mp4" * (i + 1))
    return d


def test_every_consecutive_pair_is_one_join_with_both_files_named(tmp_path: Path):
    d = _chunks(tmp_path, 3)
    boxes = {("chunk_0000", "last"): box(640, 300, 200),
             ("chunk_0001", "first"): box(740, 300, 200),
             ("chunk_0001", "last"): box(640, 300, 200),
             ("chunk_0002", "first"): None}

    def frame_at(video: Path, which: str) -> Path:
        return Path(f"{video.stem}|{which}")

    def detect(frame: Path):
        stem, which = frame.name.split("|")
        return boxes[(stem, which)]

    joins = jj.scan_joins(d, frame_at=frame_at, detect=detect)
    assert [(j.before, j.after, j.verdict) for j in joins] == [(0, 1, "jump"), (1, 2, "no_face")]
    assert joins[0].before_path.endswith("chunk_0000.mp4")
    assert joins[0].before_size == 3 and joins[0].after_size == 6


def test_report_header_carries_provenance_and_thresholds(tmp_path: Path):
    d = _chunks(tmp_path, 2)
    joins = jj.scan_joins(d, frame_at=lambda v, w: Path(f"{v.stem}|{w}"),
                          detect=lambda f: box(640, 300, 200))
    out = io.StringIO()
    jj.write_report(joins, out, input_dir=d)
    text = out.getvalue()
    assert f"# input_dir={d.resolve()}" in text
    assert "shift_limit=0.03" in text and "size_limit=0.1" in text
    rows = list(csv.DictReader(line for line in text.splitlines() if not line.startswith("#")))
    assert rows[0]["verdict"] == "steady" and rows[0]["before_path"].endswith("chunk_0000.mp4")


def test_cli_exits_1_when_any_join_jumps(tmp_path: Path, monkeypatch):
    d = _chunks(tmp_path, 2)
    sides = iter([box(640, 300, 200), box(900, 300, 200)])
    monkeypatch.setattr(jj, "_default_frame_at", lambda tmp: (lambda v, w: Path("x")))
    monkeypatch.setattr(jj, "_default_detect", lambda model: (lambda f: next(sides)))
    out = tmp_path / "joins.csv"
    assert jj.main([str(d), "--out", str(out)]) == 1
    assert "jump" in out.read_text()


def test_cli_refuses_a_directory_with_fewer_than_two_chunks(tmp_path: Path):
    d = _chunks(tmp_path, 1)
    assert jj.main([str(d)]) == 2


def test_files_whose_ids_are_not_adjacent_are_not_a_join(tmp_path: Path):
    d = tmp_path / "chunks"
    d.mkdir()
    for i in (3, 4, 9):
        (d / f"chunk_{i:04d}.mp4").write_bytes(b"x")
    joins = jj.scan_joins(d, frame_at=lambda v, w: Path("f"), detect=lambda f: box(640, 300, 200))
    assert [(j.before, j.after) for j in joins] == [(3, 4)]
