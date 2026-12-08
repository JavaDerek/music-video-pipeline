"""Tests for the structured lyrics drafter (issue #129, part 2).

Fully offline: the transcript is a list of synthetic heard words built here,
the way ``draft_lyrics`` writes them to ``*.words.json``. Names and lyrics are
invented; the cast is the shared test cast (Dianne, Marcus).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from music_video_maker import draft_lyrics
from music_video_maker.lyrics import LyricsError, parse_lyrics_text
from music_video_maker.structured_draft import (
    HeardWord,
    StructuredDraftError,
    draft_structure,
    load_heard_words,
    parse_plain_lyrics,
    write_structured_draft,
)
from tests.harness.factories import make_cast_dict

CAST = ("Dianne", "Marcus")

PLAIN = """\
Dianne Holloway: The river keeps its secrets well tonight
And every lantern burns a little low
Marcus: I counted all the bridges in the dark
and none of them would hold my weight
Both: Hold the line and wait for morning
Hold the line until it comes
Liner notes (recorded in the spring, twenty twenty)
Dianne: Silver on the water shining
If you want your freedom
then let it go
"""


def _sung(start: float, text: str, step: float = 0.4) -> list[HeardWord]:
    """Words heard one after another from ``start``, ``step`` seconds apart."""
    out = []
    for i, word in enumerate(text.split()):
        t = start + i * step
        out.append(HeardWord(text=word, start=round(t, 2), end=round(t + step * 0.8, 2)))
    return out


def _song() -> list[HeardWord]:
    """The plain lyrics as actually sung: chorus twice, the last verse twice,
    with Whisper-style mishearings (about a quarter of the words), and the
    credit line never sung."""
    return [
        *_sung(10.0, "the river keeps its secrets well tonight"),
        *_sung(13.0, "and every lantern turns a little low"),
        *_sung(20.0, "I counted all the bridges in the dark"),
        *_sung(24.0, "and none of them could hold my wait"),
        *_sung(30.0, "hold the line and wait for mourning"),
        *_sung(33.0, "hold the line until it comes"),
        *_sung(40.0, "hold the line and weight for morning"),
        *_sung(43.0, "old the line until it comes"),
        *_sung(60.0, "silver on the water shining"),
        *_sung(63.0, "if you want freedom"),
        *_sung(65.0, "then let it go"),
        *_sung(70.0, "silver on the water shining"),
        *_sung(73.0, "if you want freedom"),
        *_sung(75.0, "then let it go"),
    ]


def _body(text: str) -> list[str]:
    return [line for line in text.splitlines() if line and not line.startswith("#!")]


def _notes(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith("#!")]


# -- parsing the operator's plain lyrics ---------------------------------- #


def test_prose_headings_become_cast_tags_and_the_words_stay_verbatim():
    plain = parse_plain_lyrics(PLAIN, CAST)

    texts = [line.text for line in plain.lines]
    assert texts[0] == "The river keeps its secrets well tonight"
    assert texts[2] == "I counted all the bridges in the dark"
    assert plain.tag_of(0) == ("Dianne",)
    assert plain.tag_of(1) == ("Dianne",)
    assert plain.tag_of(2) == ("Marcus",)
    assert plain.tag_of(4) == ("Dianne", "Marcus")
    # The short form later in the song resolves to the same cast name.
    assert plain.tag_of(texts.index("Silver on the water shining")) == ("Dianne",)


def test_both_and_all_mean_the_whole_cast():
    plain = parse_plain_lyrics("All: one\nBoth: two\nEveryone: three\n", CAST)
    assert [plain.tag_of(i) for i in range(3)] == [("Dianne", "Marcus")] * 3


def test_a_colon_line_that_names_nobody_in_the_cast_is_a_lyric():
    plain = parse_plain_lyrics("Dianne: hello\nRemember: the night we met\n", CAST)
    assert [line.text for line in plain.lines] == ["hello", "Remember: the night we met"]
    assert plain.tag_of(1) == ("Dianne",)


def test_without_a_cast_the_first_word_of_each_heading_is_the_name():
    plain = parse_plain_lyrics(PLAIN, None)
    assert plain.cast == ("Dianne", "Marcus")
    assert plain.tag_of(4) == ("Dianne", "Marcus")


def test_typographic_apostrophes_are_kept_as_written():
    plain = parse_plain_lyrics("Dianne: You don’t know\n", CAST)
    assert plain.lines[0].text == "You don’t know"


def test_plain_lyrics_with_no_lines_are_refused():
    with pytest.raises(StructuredDraftError, match="no lyric lines"):
        parse_plain_lyrics("\n\n", CAST)


# -- expanding repeats ----------------------------------------------------- #


def test_every_section_is_emitted_in_sung_order_with_the_operators_words():
    draft = draft_structure(parse_plain_lyrics(PLAIN, CAST), _song())
    body = _body(draft.text)

    assert body == [
        "[Dianne] The river keeps its secrets well tonight",
        "And every lantern burns a little low",
        "[Marcus] I counted all the bridges in the dark",
        "and none of them would hold my weight",
        "[Dianne & Marcus] Hold the line and wait for morning",
        "Hold the line until it comes",
        "[Dianne & Marcus] Hold the line and wait for morning",
        "Hold the line until it comes",
        "Liner notes (recorded in the spring, twenty twenty)",
        "[Dianne] Silver on the water shining",
        "If you want your freedom",
        "then let it go",
        "[Dianne] Silver on the water shining",
        "If you want your freedom",
        "then let it go",
    ]


def test_a_repeat_the_plain_lyrics_did_not_write_out_is_marked_new_with_its_source():
    draft = draft_structure(parse_plain_lyrics(PLAIN, CAST), _song())
    lines = draft.text.splitlines()

    second_chorus = [i for i, line in enumerate(lines) if line.startswith("[Dianne & Marcus]")][1]
    note = lines[second_chorus - 1]
    assert note.startswith("#! 0:40")
    assert "NEW" in note
    assert "repeat of" in note
    assert "0:30" in note  # where it was first sung
    assert "singer [Dianne & Marcus] copied from its first occurrence" in note


def test_a_time_marker_precedes_every_section():
    draft = draft_structure(parse_plain_lyrics(PLAIN, CAST), _song())
    lines = draft.text.splitlines()

    for i, line in enumerate(lines):
        if line.startswith("["):
            assert re.match(r"#! \d+:\d\d", lines[i - 1]), (i, line, lines[i - 1])
    assert lines[lines.index("[Marcus] I counted all the bridges in the dark") - 1].startswith(
        "#! 0:20"
    )


def test_first_occurrences_are_not_marked_new():
    draft = draft_structure(parse_plain_lyrics(PLAIN, CAST), _song())
    lines = draft.text.splitlines()
    first_chorus = lines.index("[Dianne & Marcus] Hold the line and wait for morning")
    assert "NEW" not in lines[first_chorus - 1]


def test_a_repeat_of_one_line_mid_section_is_emitted_with_its_sections_singer():
    plain = parse_plain_lyrics(
        "Dianne: still believing in the morning\nspeak your mind waste your time\n"
        "Marcus: goodbye now\n",
        CAST,
    )
    heard = [
        *_sung(1.0, "still believing in the morning"),
        *_sung(3.0, "speak your mind waste your time"),
        *_sung(6.0, "speak your mind waste your time"),
        *_sung(9.0, "goodbye now"),
    ]
    body = _body(draft_structure(plain, heard).text)
    assert body == [
        "[Dianne] still believing in the morning",
        "speak your mind waste your time",
        "[Dianne] speak your mind waste your time",
        "[Marcus] goodbye now",
    ]


def test_a_partial_hearing_is_kept_whole_and_flagged():
    plain = parse_plain_lyrics("Dianne: you want your freedoms who am I to keep them\n", CAST)
    heard = [
        *_sung(1.0, "you want your freedoms who am I to keep them"),
        *_sung(8.0, "you want your freedoms"),
    ]
    text = draft_structure(plain, heard).text
    assert _body(text) == ["[Dianne] you want your freedoms who am I to keep them"] * 2
    assert any("only 4 of 10 words heard" in note for note in _notes(text))


# -- flags ----------------------------------------------------------------- #


def test_a_line_heard_nowhere_is_kept_and_flagged_not_deleted():
    draft = draft_structure(parse_plain_lyrics(PLAIN, CAST), _song())
    lines = draft.text.splitlines()

    stray = lines.index("Liner notes (recorded in the spring, twenty twenty)")
    assert "NOT HEARD" in lines[stray - 1]
    assert draft.unheard == ("Liner notes (recorded in the spring, twenty twenty)",)


def test_a_consistent_disagreement_is_flagged_naming_both_and_the_words_are_unchanged():
    draft = draft_structure(parse_plain_lyrics(PLAIN, CAST), _song())
    lines = draft.text.splitlines()

    first = lines.index("If you want your freedom")
    note = lines[first - 1]
    assert note.startswith("#!")
    assert "If you want your freedom" in note
    assert "if you want freedom" in note
    assert "2 of 2" in note
    assert lines.count("If you want your freedom") == 2


def test_a_one_off_mishearing_is_not_flagged():
    draft = draft_structure(parse_plain_lyrics(PLAIN, CAST), _song())
    notes = " ".join(_notes(draft.text))
    # "burns" was heard as "turns" once only; the chorus's mishearings differ.
    assert "turns" not in notes
    assert "mourning" not in notes
    assert len(draft.disagreements) == 1


def test_singing_the_plain_lyrics_never_mention_is_reported_where_it_was_heard():
    plain = parse_plain_lyrics("Dianne: hold the line and wait for morning\n", CAST)
    heard = [
        *_sung(1.0, "hold the line and wait for morning"),
        *_sung(65.0, "pepper carrots under every stone tonight"),
    ]
    text = draft_structure(plain, heard).text
    assert any(
        note.startswith("#! 1:05") and "pepper carrots under every stone tonight" in note
        for note in _notes(text)
    )
    assert _body(text) == ["[Dianne] hold the line and wait for morning"]


def test_untagged_plain_lyrics_draft_without_tags():
    plain = parse_plain_lyrics("one two three four\nfive six seven eight\n", None)
    heard = [*_sung(1.0, "one two three four five six seven eight"),
             *_sung(9.0, "one two three four five six seven eight")]
    assert _body(draft_structure(plain, heard).text) == [
        "one two three four",
        "five six seven eight",
        "one two three four",
        "five six seven eight",
    ]


def test_an_empty_transcript_is_refused():
    with pytest.raises(StructuredDraftError, match="no heard words"):
        draft_structure(parse_plain_lyrics(PLAIN, CAST), [])


# -- the gate -------------------------------------------------------------- #


def test_stage_1_refuses_the_structured_draft_and_reads_it_once_reviewed(tmp_path):
    words = tmp_path / "t.words.json"
    _write_words(words, _song())
    out = tmp_path / "lyrics.draft.txt"
    plain = tmp_path / "plain.txt"
    plain.write_text(PLAIN)

    write_structured_draft(plain, words, out, cast=CAST)

    cast = make_cast_dict()
    with pytest.raises(LyricsError, match="draft"):
        parse_lyrics_text(out.read_text(), cast, "Dianne")
    reviewed = "\n".join(
        line for line in out.read_text().splitlines()
        if not line.startswith("#!") and not line.startswith("Liner notes")
    )
    lines = parse_lyrics_text(reviewed, cast, "Dianne")
    assert len(lines) == 14
    assert lines[4].characters == ("Dianne", "Marcus")


def test_the_header_names_the_inputs_and_how_to_accept_the_draft(tmp_path):
    words = tmp_path / "t.words.json"
    _write_words(words, _song())
    plain = tmp_path / "plain.txt"
    plain.write_text(PLAIN)
    out = tmp_path / "lyrics.draft.txt"

    write_structured_draft(plain, words, out, cast=CAST)

    header = out.read_text().split("\n\n", 1)[0]
    assert "plain.txt" in header
    assert "t.words.json" in header
    assert "delete every line" in header
    assert str(tmp_path) not in header


def test_an_existing_draft_is_not_overwritten_without_force(tmp_path):
    words = tmp_path / "t.words.json"
    _write_words(words, _song())
    plain = tmp_path / "plain.txt"
    plain.write_text(PLAIN)
    out = tmp_path / "lyrics.draft.txt"
    out.write_text("my corrections")

    with pytest.raises(StructuredDraftError, match="--force"):
        write_structured_draft(plain, words, out, cast=CAST)
    write_structured_draft(plain, words, out, cast=CAST, force=True)
    assert "my corrections" not in out.read_text()


def test_unvoiced_words_in_the_transcript_are_not_evidence(tmp_path):
    words = tmp_path / "t.words.json"
    words.write_text(json.dumps({"words": [
        {"text": "hello", "start": 1.0, "end": 1.2, "voiced": True},
        {"text": "phantom", "start": 5.0, "end": 5.2, "voiced": False},
    ]}))
    assert [w.text for w in load_heard_words(words)] == ["hello"]


def test_a_missing_transcript_or_lyrics_file_is_refused(tmp_path):
    plain = tmp_path / "plain.txt"
    plain.write_text(PLAIN)
    with pytest.raises(StructuredDraftError, match="no transcript"):
        write_structured_draft(plain, tmp_path / "nope.json", tmp_path / "o.txt", cast=CAST)
    words = tmp_path / "t.words.json"
    _write_words(words, _song())
    with pytest.raises(StructuredDraftError, match="no plain lyrics"):
        write_structured_draft(tmp_path / "nope.txt", words, tmp_path / "o.txt", cast=CAST)


# -- CLI ------------------------------------------------------------------- #


def test_main_drafts_from_plain_lyrics_and_an_existing_transcript(tmp_path):
    words = tmp_path / "t.words.json"
    _write_words(words, _song())
    plain = tmp_path / "plain.txt"
    plain.write_text(PLAIN)
    out = tmp_path / "lyrics.draft.txt"

    code = draft_lyrics.main([
        "--lyrics", str(plain), "--words", str(words), "--cast", "Dianne, Marcus",
        "--out", str(out),
    ])

    assert code == 0
    assert "[Dianne & Marcus] Hold the line and wait for morning" in out.read_text()


def test_main_transcribes_the_stem_first_when_no_transcript_is_given(tmp_path, monkeypatch):
    stem = tmp_path / "vocals.wav"
    stem.write_bytes(b"x")
    plain = tmp_path / "plain.txt"
    plain.write_text("Dianne: count the days\n")
    out = tmp_path / "lyrics.draft.txt"
    calls = []

    def fake_write_draft(stem_path, asr_out, **kwargs):
        calls.append((stem_path, asr_out))
        words_path = asr_out.with_name(f"{asr_out.stem}.words.json")
        _write_words(words_path, _sung(1.0, "count the days"))

        class _R:
            pass

        result = _R()
        result.words_path = words_path
        return result

    monkeypatch.setattr(draft_lyrics, "write_draft", fake_write_draft)
    code = draft_lyrics.main(["--stem", str(stem), "--lyrics", str(plain), "--out", str(out)])

    assert code == 0
    assert calls and calls[0][1] != out
    assert "[Dianne] count the days" in out.read_text()


def test_main_needs_a_stem_or_a_transcript(tmp_path, caplog):
    plain = tmp_path / "plain.txt"
    plain.write_text(PLAIN)
    code = draft_lyrics.main(["--lyrics", str(plain), "--out", str(tmp_path / "o.txt")])
    assert code == 1
    assert "--words" in caplog.text


def test_main_refuses_a_transcript_without_plain_lyrics(tmp_path, caplog):
    words = tmp_path / "t.words.json"
    _write_words(words, _song())
    code = draft_lyrics.main(["--words", str(words), "--out", str(tmp_path / "o.txt")])
    assert code == 1
    assert "--lyrics" in caplog.text


def _write_words(path: Path, words: list[HeardWord]) -> None:
    path.write_text(json.dumps({"words": [
        {"text": w.text, "start": w.start, "end": w.end, "probability": 0.9, "voiced": True}
        for w in words
    ]}))


# -- two strands at once: proposed [simultaneously] blocks (#129) ----------- #
#
# A synthetic stereo stem, 8 kHz: Dianne a harmonic tone panned left, Marcus a
# different one panned right, each "syllable"-gated on and off so loudness rises
# and falls the way singing does. Sections, in order:
#   1-5 s   Dianne solo (left)              6-10 s  Marcus solo (right)
#   11-17 s both, the same gates (a line sung together)
#   18-26 s TWO STRANDS: Dianne left (louder, heard), Marcus right on his own gates
#   27-31 s Marcus solo moved LEFT (one voice; the mix moved him)
# Only 18-26 is two strands. The moved solo is the trap a pan detector falls in.

SR = 8000
STEREO_PLAIN = """\
Dianne: The river keeps its secrets well tonight
Marcus: I counted all the bridges in the dark
Both: Hold the line and wait for morning
Dianne: Silver on the water shining bright
Marcus: Lanterns low along the harbour wall
"""
COUNTER_LINE = "under every bridge a quiet song"


def _voice(freq: float, t: float) -> float:
    import math

    return 0.4 * math.sin(2 * math.pi * freq * t) + 0.15 * math.sin(4 * math.pi * freq * t)


def _gate(t: float, period: float, on: float, phase: float = 0.0) -> float:
    return 1.0 if ((t + phase) % period) < on else 0.0


def _stereo_stem(path: Path, *, two_strands: bool = True) -> Path:
    import struct
    import wave

    frames = bytearray()
    for n in range(int(32 * SR)):
        t = n / SR
        a = b = 0.0
        a_gain = b_gain = (0.0, 0.0)
        if 1 <= t < 5:
            a, a_gain = _voice(220, t) * _gate(t, 0.5, 0.35), (1.0, 0.15)
        elif 6 <= t < 10:
            b, b_gain = _voice(330, t) * _gate(t, 0.5, 0.35), (0.15, 1.0)
        elif 11 <= t < 17:
            g = _gate(t, 0.6, 0.45)
            a, a_gain = _voice(220, t) * g, (1.0, 0.15)
            b, b_gain = _voice(330, t) * g, (0.15, 1.0)
        elif 18 <= t < 26:
            a, a_gain = _voice(220, t) * _gate(t, 0.5, 0.35), (1.0, 0.15)
            if two_strands:
                b, b_gain = _voice(330, t) * _gate(t, 0.73, 0.4, 0.3), (0.1, 0.6)
        elif 27 <= t < 31:
            b, b_gain = _voice(330, t) * _gate(t, 0.5, 0.35), (1.0, 0.1)
        left = a * a_gain[0] + b * b_gain[0]
        right = a * a_gain[1] + b * b_gain[1]
        frames += struct.pack("<hh", int(left * 32000), int(right * 32000))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(SR)
        handle.writeframes(bytes(frames))
    return path


def _stereo_song() -> list[HeardWord]:
    return [
        *_sung(1.2, "the river keeps its secrets well tonight", step=0.5),
        *_sung(6.2, "I counted all the bridges in the dark", step=0.45),
        *_sung(11.2, "hold the line and wait for morning", step=0.8),
        *_sung(18.2, "silver on the water shining bright", step=1.2),
        *_sung(27.2, "lanterns low along the harbour wall", step=0.55),
    ]


@pytest.fixture(scope="module")
def stereo_stem(tmp_path_factory) -> Path:
    return _stereo_stem(tmp_path_factory.mktemp("stereo") / "vocals.wav")


@pytest.fixture(scope="module")
def one_strand_stem(tmp_path_factory) -> Path:
    return _stereo_stem(tmp_path_factory.mktemp("mono") / "vocals.wav", two_strands=False)


def _read(path: Path):
    from music_video_maker.stereo_placement import read_wav

    return read_wav(path)


def test_two_strands_at_once_become_a_proposed_simultaneously_block(stereo_stem):
    pytest.importorskip("numpy")
    plain = parse_plain_lyrics(STEREO_PLAIN, CAST)

    draft = draft_structure(plain, _stereo_song(), stereo=_read(stereo_stem))

    assert [round(p.section.start) for p in draft.two_strands] == [18]
    lines = draft.text.splitlines()
    start = lines.index("[simultaneously]")
    end = lines.index("[/simultaneously]")
    assert [ln for ln in lines[start:end + 1] if not ln.lstrip().startswith("#!")] == [
        "[simultaneously]",
        "  [Dianne]",
        "  Silver on the water shining bright",
        "  [Marcus]",
        "[/simultaneously]",
    ]
    block_notes = "\n".join(lines[start:end])
    assert "WRITE THE SECOND STRAND'S WORDS HERE" in block_notes
    assert "on the right, where Marcus's solo lines sit (0:06)" in block_notes
    assert "Dianne's never do" in block_notes
    evidence = "\n".join(lines[start - 4:start])
    assert "0:18-0:25 TWO STRANDS AT ONCE?" in evidence
    assert "loudness correlation" in evidence and "L/R correlation" in evidence
    assert "quieter right side" in evidence


def test_a_line_sung_together_and_a_solo_that_moved_sides_are_not_proposed(stereo_stem):
    np = pytest.importorskip("numpy")
    from music_video_maker.structured_draft import _Stereo

    st = _Stereo(_read(stereo_stem))
    together = st.measure(11.2, 16.8)
    moved = st.measure(27.2, 30.9)
    strands = st.measure(18.2, 25.8)
    solo = st.measure(1.2, 4.8)
    # Both sides carry voice in a duet sung together, but they move as one.
    assert together.both_sides > 0.3 and together.envelope_corr > 0.6
    assert not together.two_strands
    # One voice, wherever the mix put it, never fills both sides.
    assert moved.both_sides < 0.1 and solo.both_sides < 0.1
    assert moved.balance_db > 3 and not moved.two_strands
    assert strands.two_strands and strands.quieter_side == "right"
    assert np.isfinite(strands.sample_corr)


def test_the_second_strands_words_come_from_the_plain_lyrics_when_written(stereo_stem):
    pytest.importorskip("numpy")
    text = STEREO_PLAIN.replace(
        "Marcus: Lanterns", f"Marcus: {COUNTER_LINE}\nMarcus: Lanterns"
    )
    plain = parse_plain_lyrics(text, CAST)

    draft = draft_structure(plain, _stereo_song(), stereo=_read(stereo_stem))

    lines = draft.text.splitlines()
    block = lines[lines.index("[simultaneously]"):lines.index("[/simultaneously]")]
    assert f"  {COUNTER_LINE}" in block
    assert not any("WRITE THE SECOND STRAND" in ln for ln in block)
    assert "NOT HEARD" not in draft.text
    assert draft.unheard == ()
    assert lines.count(COUNTER_LINE) + lines.count(f"  {COUNTER_LINE}") == 1


def test_the_reviewed_block_is_read_by_stage_1_as_spine_and_counterpoint(stereo_stem, tmp_path):
    pytest.importorskip("numpy")
    plain = tmp_path / "plain.txt"
    plain.write_text(STEREO_PLAIN)
    words = tmp_path / "t.words.json"
    _write_words(words, _stereo_song())
    out = tmp_path / "lyrics.draft.txt"

    write_structured_draft(plain, words, out, cast=CAST, stereo=stereo_stem)

    text = out.read_text()
    assert "stereo stem: vocals.wav   1 section(s) proposed" in text
    reviewed_lines = []
    for line in text.splitlines():
        if "WRITE THE SECOND STRAND'S WORDS HERE" in line:
            reviewed_lines.append(f"  {COUNTER_LINE}")
        elif not line.lstrip().startswith("#!"):
            reviewed_lines.append(line)
    doc = parse_lyrics_text("\n".join(reviewed_lines), make_cast_dict(), "Dianne")
    assert [ln.text for ln in doc][3] == "Silver on the water shining bright"
    assert len(doc.counterpoint) == 1
    assert doc.counterpoint[0].characters == ("Marcus",)
    assert doc.counterpoint[0].texts == (COUNTER_LINE,)
    # After the block, the next line is tagged explicitly.
    assert [ln for ln in doc][4].characters == ("Marcus",)


def test_without_a_second_strand_the_stereo_draft_is_byte_identical(one_strand_stem):
    pytest.importorskip("numpy")
    plain = parse_plain_lyrics(STEREO_PLAIN, CAST)

    with_stereo = draft_structure(plain, _stereo_song(), stereo=_read(one_strand_stem))
    without = draft_structure(plain, _stereo_song())

    assert with_stereo.two_strands == ()
    assert with_stereo.text == without.text
    # The existing song's draft is untouched by the new code path too.
    assert draft_structure(parse_plain_lyrics(PLAIN, CAST), _song()).text == (
        draft_structure(parse_plain_lyrics(PLAIN, CAST), _song(), stereo=None).text
    )


def test_a_mono_stem_is_refused_for_two_strand_proposals(tmp_path):
    pytest.importorskip("numpy")
    import wave

    mono = tmp_path / "mono.wav"
    with wave.open(str(mono), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SR)
        handle.writeframes(b"\x00\x00" * SR)
    plain = parse_plain_lyrics(STEREO_PLAIN, CAST)
    with pytest.raises(StructuredDraftError, match="stereo vocal stem"):
        draft_structure(plain, _stereo_song(), stereo=_read(mono))


def test_without_numpy_the_stereo_step_names_the_extra(tmp_path, monkeypatch):
    import sys

    path = tmp_path / "tiny.wav"
    import wave

    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(SR)
        handle.writeframes(b"\x00\x00\x00\x00" * SR)
    monkeypatch.setitem(sys.modules, "numpy", None)
    plain = parse_plain_lyrics(STEREO_PLAIN, CAST)
    with pytest.raises(StructuredDraftError, match=r"\[stereo\]"):
        draft_structure(plain, _stereo_song(), stereo=_read(path))


def test_an_unreadable_stereo_stem_is_a_draft_error(tmp_path):
    plain = tmp_path / "plain.txt"
    plain.write_text(STEREO_PLAIN)
    words = tmp_path / "t.words.json"
    _write_words(words, _stereo_song())
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not a wav")
    with pytest.raises(StructuredDraftError, match="RIFF"):
        write_structured_draft(plain, words, tmp_path / "o.txt", cast=CAST, stereo=bad)


def test_main_proposes_blocks_with_stereo(stereo_stem, tmp_path, caplog):
    pytest.importorskip("numpy")
    import logging

    words = tmp_path / "t.words.json"
    _write_words(words, _stereo_song())
    plain = tmp_path / "plain.txt"
    plain.write_text(STEREO_PLAIN)
    out = tmp_path / "lyrics.draft.txt"
    with caplog.at_level(logging.INFO):
        code = draft_lyrics.main([
            "--lyrics", str(plain), "--words", str(words), "--cast", "Dianne,Marcus",
            "--stereo", str(stereo_stem), "--out", str(out),
        ])
    assert code == 0
    assert "[simultaneously]" in out.read_text()
    assert "1 [simultaneously] block(s) proposed" in caplog.text


def test_main_refuses_stereo_without_plain_lyrics(tmp_path, caplog):
    code = draft_lyrics.main(["--stereo", str(tmp_path / "v.wav"), "--out", str(tmp_path / "o")])
    assert code == 1
    assert "--stereo" in caplog.text


def test_the_second_strands_singer_when_several_or_nobody_sit_on_its_side(stereo_stem):
    pytest.importorskip("numpy")
    from music_video_maker.structured_draft import DraftSection, _second_singer, _Stereo

    st = _Stereo(_read(stereo_stem))
    sections = [
        DraftSection(1.2, 4.8, ("Dianne",), (0,)),     # left
        DraftSection(27.2, 30.9, ("Marcus",), (1,)),   # left too: the mix moved him
        DraftSection(6.2, 9.8, ("Marcus",), (2,)),     # right
    ]
    singer, note = _second_singer(st, sections, "left", ("Dianne",), CAST)
    assert singer == ("Dianne",) and "Marcus also sang solo there" in note
    singer, note = _second_singer(st, sections[:2], "right", ("Dianne", "Marcus"), CAST)
    assert singer == ("Dianne", "Marcus") and "nobody's solo lines sit on the right" in note
