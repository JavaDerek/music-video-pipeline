"""The evidence a finished run used, saved beside its run_state.json (#117).

Answering "why is the mouth shut on this half-word?" after a render meant re-aligning by hand
and trusting that the new alignment matched the one the run used. A run now writes the word
timings it sliced against and what it knew about every join, so a finding on the review page
can be traced to the evidence the run itself had.
"""

from __future__ import annotations

import json
from pathlib import Path

from music_video_maker import run_evidence as ev
from music_video_maker.alignment_quality import AlignmentQualityReport, LowConfidenceWord
from music_video_maker.contracts import AlignedSegment, AlignmentResult, AudioChunk, WordTiming
from music_video_maker.join_witness import JoinCheck, JoinFinding


def _alignment() -> AlignmentResult:
    return AlignmentResult(
        (
            AlignedSegment(0, "life forevermore", 1.0, 3.0,
                           (WordTiming("life", 1.0, 1.6), WordTiming("forevermore", 1.7, 3.0)),
                           characters=("Dianne",)),
            AlignedSegment(1, "he won", 6.0, 7.0,
                           (WordTiming("he", 6.0, 6.3), WordTiming("won", 6.4, 7.0))),
        ),
        10.0,
    )


def _chunk(cid: int, start: float, end: float) -> AudioChunk:
    return AudioChunk(chunk_id=cid, audio_file=Path(f"chunk_{cid:03d}.wav"), start=start, end=end,
                      text="",
                      frame_count=round((end - start) * 24))


def _report() -> AlignmentQualityReport:
    return AlignmentQualityReport(word_confidences=(
        LowConfidenceWord(0, "life", 1.0, 1.6, 0.91),
        LowConfidenceWord(1, "won", 6.4, 7.0, 0.02),
    ))


def test_the_alignment_record_carries_every_word_with_its_confidence():
    record = ev.alignment_record(_alignment(), _report())
    assert record["track_duration"] == 10.0
    seg0, seg1 = record["segments"]
    assert seg0["characters"] == ["Dianne"]
    assert seg0["words"][0] == {"word": "life", "start": 1.0, "end": 1.6, "probability": 0.91}
    assert seg0["words"][1]["probability"] is None      # not reported, never invented
    assert seg1["words"][1]["probability"] == 0.02


def test_a_join_inside_a_word_names_the_word_and_its_depth():
    chunks = [_chunk(0, 0.0, 2.0), _chunk(1, 2.0, 8.0), _chunk(2, 8.0, 10.0)]
    joins = ev.join_records(chunks, _alignment())
    assert [(j["chunk_before"], j["chunk_after"], j["seconds"]) for j in joins] == [
        (0, 1, 2.0), (1, 2, 8.0)]
    first, second = joins
    assert first["inside_segment"] == 0
    assert first["segment_depth_seconds"] == 1.0
    assert first["inside_word"] == "forevermore"
    assert second["inside_segment"] is None and second["inside_word"] is None


def test_the_join_witness_finding_is_recorded_on_its_join():
    chunks = [_chunk(0, 0.0, 2.0), _chunk(1, 2.0, 10.0)]
    check = JoinCheck(1, (JoinFinding(0, 1, 2.0, "forevermore", 1.7, 3.0, 3.4),))
    (join,) = ev.join_records(chunks, _alignment(), join_check=check)
    assert join["witness"] == {"heard_word": "forevermore", "word_start": 1.7, "word_end": 3.0,
                               "nearest_pause": 3.4}
    (unchecked,) = ev.join_records(chunks, _alignment())
    assert unchecked["witness"] is None


def test_write_puts_both_files_beside_run_state_with_their_source(tmp_path: Path):
    audio = tmp_path / "master.wav"
    audio.write_bytes(b"RIFF....")
    chunks = [_chunk(0, 0.0, 2.0), _chunk(1, 2.0, 10.0)]
    written = ev.write_run_evidence(tmp_path / "chunks", audio=audio, alignment=_alignment(),
                                    quality_report=_report(), chunks=chunks)
    assert sorted(p.name for p in written) == ["alignment.json", "joins.json"]
    alignment = json.loads((tmp_path / "chunks" / "alignment.json").read_text())
    joins = json.loads((tmp_path / "chunks" / "joins.json").read_text())
    for doc in (alignment, joins):
        assert doc["source"]["audio"] == str(audio)
        assert doc["source"]["size"] == 8
        assert "mtime" in doc["source"]
    assert len(joins["joins"]) == 1


def test_a_render_writes_both_files_for_every_timeline_and_prepare_writes_none(tmp_path: Path):
    from music_video_maker import cli
    from tests.test_prologue_cli import PrologueRig

    rig = PrologueRig(tmp_path)
    chunks_dir = rig.config.chunks_dir
    cli.prepare_timelines(rig.config, align_model=rig.align_model)
    assert not (chunks_dir / "alignment.json").exists()
    rig.run(chunk_count=12)
    for directory in (chunks_dir, chunks_dir / "prologue"):
        assert (directory / "alignment.json").is_file()
        assert (directory / "joins.json").is_file()
        assert (directory / "run_state.json").is_file()
    prologue = json.loads((chunks_dir / "prologue" / "alignment.json").read_text())
    assert prologue["source"]["audio"].endswith("prologue.wav")
