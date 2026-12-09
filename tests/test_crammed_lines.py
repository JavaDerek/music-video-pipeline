"""A line crammed onto the previous phrase's tail before a long break (#132).

Synthetic fixtures only. The shape: the aligner puts a short line on the fading tail of a held
note, the vocal stem is then silent for many seconds, and singing resumes later. Nothing in
#71/#80 flags it (voice under the placement; true silence in the gap).
"""

from __future__ import annotations

import array
import math

import pytest

from music_video_maker import crammed_lines as cl
from music_video_maker import override_proposals as op
from music_video_maker.alignment_quality import FINDING_CRAMMED_BEFORE_BREAK, Severity
from music_video_maker.contracts import AlignedSegment, AlignmentResult, WordTiming
from music_video_maker.voicing import PcmAudio

RATE = 16000


def _audio(seconds, bursts):
    samples = array.array("h", [3] * int(seconds * RATE))
    for start, end, amp in bursts:
        for i in range(int(start * RATE), int(end * RATE)):
            samples[i] = int(amp * math.sin(2 * math.pi * 220 * i / RATE))
    return PcmAudio(samples, RATE)


def _seg(index, text, start, end):
    words = text.split()
    step = (end - start) / len(words)
    return AlignedSegment(index, text, start, end, tuple(
        WordTiming(w, start + k * step, start + (k + 1) * step) for k, w in enumerate(words)))


def _lines(n=8, start=1.0):
    """n ordinary lines: 4 words per 2.0 s (0.5 s/word), a short breath apart."""
    return [_seg(i, "one two three four", start + i * 2.4, start + i * 2.4 + 2.0)
            for i in range(n)]


def _song(*, crammed_end=24.0, resume=40.0, line_words="a b c d e f", cram_len=1.5):
    """Eight ordinary lines to ~20 s, then a six-word line squeezed into ``cram_len`` seconds
    on a decaying tail, silence, then voice at ``resume``."""
    lines = _lines()
    last = lines[-1].end
    cram = _seg(8, line_words, last + 0.2, last + 0.2 + cram_len)
    after = _seg(9, "later line here now", resume + 0.5, resume + 2.5)
    segs = lines + [cram, after]
    bursts = [(s.start, s.end, 8000) for s in lines]
    bursts.append((cram.start, cram.start + 0.5, 3000))   # only the tail's start is voiced
    bursts.append((resume, resume + 4.0, 8000))
    return AlignmentResult(tuple(segs), 48.0), _audio(48.0, bursts), cram


def test_fires_on_a_compressed_line_before_a_long_silence_and_proposes_the_resumption():
    alignment, audio, cram = _song()
    found = cl.find_crammed_lines(alignment, audio)
    assert [p.segment_index for p in found] == [cram.index]
    p = found[0]
    assert p.start == pytest.approx(40.0, abs=0.06)
    assert p.end > p.start
    assert "crammed" in p.note.lower()
    assert (p.placed_start, p.placed_end) == (cram.start, cram.end)


def test_a_held_note_before_a_break_does_not_fire():
    # same silence, but the last line is slow (many seconds per word): not compressed
    alignment, audio, cram = _song(line_words="a b", cram_len=6.0)
    assert cl.find_crammed_lines(alignment, audio) == []


def test_a_compressed_line_without_a_long_silence_does_not_fire():
    alignment, audio, _ = _song(resume=27.5)
    assert cl.find_crammed_lines(alignment, audio) == []


def test_silence_to_the_end_of_the_track_does_not_fire():
    # no voice resumes: this is just the song ending, #80/#71's territory
    lines = _lines()
    cram = _seg(8, "a b c d e f", lines[-1].end + 0.2, lines[-1].end + 1.7)
    alignment = AlignmentResult(tuple(lines + [cram]), 60.0)
    audio = _audio(60.0, [(s.start, s.end, 8000) for s in lines]
                   + [(cram.start, cram.start + 0.5, 3000)])
    assert cl.find_crammed_lines(alignment, audio) == []


def test_a_segment_placed_inside_the_silence_is_left_to_the_phantom_checks():
    alignment, audio, cram = _song()
    segs = list(alignment.segments)
    segs.insert(-1, _seg(99, "phantom words", 30.0, 32.0))
    alignment = AlignmentResult(tuple(segs), 48.0)
    assert cl.find_crammed_lines(alignment, audio) == []


def test_too_few_segments_to_calibrate_returns_nothing():
    segs = (_seg(0, "a b c d e f", 1.0, 2.0), _seg(1, "x y", 30.0, 31.0))
    audio = _audio(40.0, [(1.0, 1.5, 8000), (30, 31, 8000)])
    assert cl.find_crammed_lines(AlignmentResult(segs, 40.0), audio) == []


def test_it_reuses_override_proposals_voiced_run_search():
    assert cl.voiced_runs is op.voiced_runs


def test_the_proposal_renders_as_a_toml_table_through_override_proposals():
    alignment, audio, cram = _song()
    toml = op.to_toml(cl.find_crammed_lines(alignment, audio))
    table = _toml_loads(toml)["alignment_override"][0]
    assert table["segment_index"] == cram.index
    assert table["start"] == pytest.approx(40.0, abs=0.06)


def _toml_loads(text):
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        import tomli as tomllib
    return tomllib.loads(text)


def test_quality_report_check_is_a_warning_and_never_moves_a_timestamp(tmp_path, monkeypatch):
    alignment, audio, cram = _song()
    findings = cl.crammed_findings(alignment.segments, audio, alignment.track_duration)
    (f,) = findings
    assert f.code == FINDING_CRAMMED_BEFORE_BREAK
    assert f.severity == Severity.WARNING
    assert f.segment_index == cram.index
    assert "[[alignment_override]]" in f.message and "40." in f.message
    assert alignment.segments[8].start == cram.start


# --------------------------------------------------------------------------- #
# The mirror image (#132, owner scope extension): a held last word split off the line
# before it and placed after a silence, on the next line's onset.
# --------------------------------------------------------------------------- #


def _held(*, tail=1.8, silence=3.3, orphan_words="gone", orphan_len=0.7, n_lines=8):
    """Ordinary lines, the last of which ends at E while the voice is held ``tail`` seconds
    longer; ``silence`` seconds of nothing; then the orphan placed at the end of the silence
    with voice returning just inside it, and a following line."""
    lines = _lines(n_lines)
    end = lines[-1].end
    tail_end = end + tail
    orphan_start = tail_end + silence
    orphan = _seg(n_lines, orphan_words, orphan_start, orphan_start + orphan_len)
    after = _seg(n_lines + 1, "the next line here", orphan.end, orphan.end + 2.0)
    bursts = [(s.start, s.end, 8000) for s in lines]
    bursts[-1] = (lines[-1].start, tail_end, 8000)          # the held word runs on
    bursts.append((orphan.end - 0.2, orphan.end + 2.0, 8000))  # voice returns at the end of it
    segs = lines + [orphan, after]
    return AlignmentResult(tuple(segs), orphan.end + 4.0), _audio(orphan.end + 4.0, bursts), \
        lines[-1], orphan, tail_end


def test_held_word_orphan_fires_and_proposes_the_voiced_tail_after_the_previous_segment():
    alignment, audio, prev, orphan, tail_end = _held()
    found = cl.find_orphaned_held_words(alignment, audio)
    assert [p.segment_index for p in found] == [orphan.index]
    p = found[0]
    assert p.start == pytest.approx(prev.end, abs=0.1)
    assert p.end == pytest.approx(tail_end, abs=0.1)
    assert (p.placed_start, p.placed_end) == (orphan.start, orphan.end)
    assert "held" in p.note.lower() and str(prev.index) in p.note


def test_held_word_orphan_needs_voice_to_continue_past_the_previous_segment():
    # the previous line ends where its voice ends: nothing was held, the orphan is just a
    # quiet word (or a phantom, which #71 owns)
    alignment, audio, *_ = _held(tail=0.1)
    assert cl.find_orphaned_held_words(alignment, audio) == []


def test_held_word_orphan_needs_a_silence_between_the_tail_and_the_segment():
    alignment, audio, *_ = _held(silence=0.5)
    assert cl.find_orphaned_held_words(alignment, audio) == []


def test_a_voiced_short_segment_is_not_an_orphan():
    alignment, audio, prev, orphan, tail_end = _held()
    loud = _audio(alignment.track_duration, [(s.start, s.end, 8000) for s in alignment.segments])
    assert cl.find_orphaned_held_words(alignment, loud) == []


def test_a_long_segment_is_not_an_orphan():
    alignment, audio, *_ = _held(orphan_words="a b c d e f g", orphan_len=3.0)
    assert cl.find_orphaned_held_words(alignment, audio) == []


def test_held_word_orphan_does_not_fire_on_the_first_detectors_case_or_ordinary_lines():
    alignment, audio, cram = _song()
    assert cl.find_orphaned_held_words(alignment, audio) == []
    # and the first detector stays quiet on the held-word shape
    h_alignment, h_audio, *_ = _held()
    assert cl.find_crammed_lines(h_alignment, h_audio) == []


def test_held_word_orphan_shares_the_voiced_run_search_and_gate():
    assert cl.voiced_runs is op.voiced_runs


def test_held_word_finding_is_a_warning_with_its_own_code_and_never_moves_a_timestamp():
    from music_video_maker.alignment_quality import FINDING_HELD_WORD_ORPHANED

    alignment, audio, prev, orphan, tail_end = _held()
    before = [(s.start, s.end) for s in alignment.segments]
    (f,) = cl.crammed_findings(alignment.segments, audio, alignment.track_duration)
    assert f.code == FINDING_HELD_WORD_ORPHANED != FINDING_CRAMMED_BEFORE_BREAK
    assert f.severity == Severity.WARNING and f.segment_index == orphan.index
    assert "[[alignment_override]]" in f.message
    assert [(s.start, s.end) for s in alignment.segments] == before


def test_held_word_proposal_renders_as_toml():
    alignment, audio, prev, orphan, tail_end = _held()
    table = _toml_loads(op.to_toml(cl.find_orphaned_held_words(alignment, audio))
                        )["alignment_override"][0]
    assert table["segment_index"] == orphan.index
    assert table["start"] == pytest.approx(prev.end, abs=0.1)


def test_override_proposals_main_path_includes_both_detectors():
    alignment, audio, *_ = _held()
    assert [p.segment_index for p in cl.find_all(alignment, audio)] == [8]


def test_held_word_orphan_needs_the_whole_gap_to_be_silent():
    alignment, audio, prev, orphan, tail_end = _held(silence=6.0)
    mid = tail_end + 2.5   # a sung burst in the middle of the gap, unplaced
    samples = audio.samples
    for i in range(int(mid * RATE), int((mid + 1.0) * RATE)):
        samples[i] = int(8000 * math.sin(2 * math.pi * 220 * i / RATE))
    assert cl.find_orphaned_held_words(alignment, audio) == []
