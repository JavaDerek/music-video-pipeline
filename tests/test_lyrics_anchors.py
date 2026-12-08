"""Interleave anchors inside ``[simultaneously]`` blocks (issue #129).

An anchor is an optional trailing ``@on <strand> "<word>"`` annotation on a
line inside a block. It states musical structure -- "this line starts on that
syllable of that word in the other strand" -- and is parsed off the line
before anything else sees it, exactly like a tag: forced alignment must never
be handed the annotation as if it were sung.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from music_video_maker.lyrics import InterleaveAnchor, LyricsError, parse_lyrics, parse_lyrics_text
from tests.harness.factories import make_cast_dict

CAST = make_cast_dict()
DEFAULT_LEAD = "Dianne"
FIXTURE = Path(__file__).parent / "fixtures" / "lyrics" / "simultaneously_anchors.txt"


def _block(spine: str, counter: str, *, spine_tag="Dianne & Marcus", counter_tag="Marcus"):
    return (
        "[simultaneously]\n"
        f"[{spine_tag}]\n{spine}\n"
        f"[{counter_tag}]\n{counter}\n"
        "[/simultaneously]\n"
    )


def _parse(text: str):
    return parse_lyrics_text(text, CAST, DEFAULT_LEAD)


# -- the fixture: spine lines anchored to counterpoint syllables ----------- #


def test_fixture_parses_and_anchor_text_never_reaches_the_transcript():
    doc = parse_lyrics(FIXTURE, CAST, DEFAULT_LEAD)

    assert [line.text for line in doc] == [
        "A line before the block",
        "Free your mind",
        "while there's time",
        "Free your head",
        "Don't be led",
    ]
    assert all("@on" not in line.text and '"' not in line.text for line in doc)
    (stream,) = doc.counterpoint
    assert all("@on" not in text for text in stream.texts)


def test_fixture_anchors_resolve_to_word_positions_and_syllables():
    doc = parse_lyrics(FIXTURE, CAST, DEFAULT_LEAD)
    (stream,) = doc.counterpoint

    assert stream.anchors == (
        InterleaveAnchor(
            written_on="spine",
            spine_line_index=2,
            spine_word=0,
            spine_syllable=0,
            spine_syllables=1,
            stream_word=5,  # "confession"
            stream_syllable=1,  # "fess"
            stream_syllables=3,
            source='@on Marcus "con|[fess]|ion"',
        ),
        InterleaveAnchor(
            written_on="spine",
            spine_line_index=3,
            spine_word=0,
            spine_syllable=0,
            spine_syllables=1,
            stream_word=10,  # "said"
            stream_syllable=0,
            stream_syllables=1,
            source='@on Marcus "said"',
        ),
        InterleaveAnchor(
            written_on="spine",
            spine_line_index=4,
            spine_word=0,
            spine_syllable=0,
            spine_syllables=1,
            stream_word=15,  # "depression"
            stream_syllable=1,  # "press"
            stream_syllables=3,
            source='@on Marcus "de|[press]|ion"',
        ),
    )


def test_raw_keeps_the_anchor_for_diagnostics():
    doc = parse_lyrics(FIXTURE, CAST, DEFAULT_LEAD)
    assert "@on Marcus" in doc[2].raw


def test_a_file_without_anchors_has_none():
    doc = _parse(_block("Spine words here", "Under words here"))
    (stream,) = doc.counterpoint
    assert stream.anchors == ()


# -- the other direction: a counterpoint line anchored to a spine word ----- #


def test_counterpoint_line_can_anchor_to_a_spine_syllable():
    doc = _parse(
        _block(
            "Free your mind\nwhile there's time",
            'first under line\nsecond under line  @on Dianne & Marcus "ti|[me]"',
        )
    )
    (stream,) = doc.counterpoint
    assert stream.texts == ("first under line", "second under line")
    assert stream.anchors == (
        InterleaveAnchor(
            written_on="counterpoint",
            spine_line_index=1,
            spine_word=2,  # "time" in "while there's time"
            spine_syllable=1,
            spine_syllables=2,
            stream_word=3,  # first word of the second under line
            stream_syllable=0,
            stream_syllables=1,
            source='@on Dianne & Marcus "ti|[me]"',
        ),
    )


def test_strand_names_match_in_any_order():
    doc = _parse(_block("Free your mind", 'under line  @on Marcus & Dianne "mind"'))
    assert doc.counterpoint[0].anchors[0].spine_word == 2


def test_bracketed_first_syllable_and_bare_word_mean_the_same():
    bare = _parse(_block("Spine line  @on Marcus \"confession\"", "a confession"))
    marked = _parse(_block("Spine line  @on Marcus \"[con]|fess|ion\"", "a confession"))
    a, b = bare.counterpoint[0].anchors[0], marked.counterpoint[0].anchors[0]
    assert (a.stream_word, a.stream_syllable) == (b.stream_word, b.stream_syllable) == (1, 0)


def test_word_match_ignores_case_and_punctuation():
    doc = _parse(_block("Spine line  @on Marcus \"led\"", "Don't be LED!"))
    assert doc.counterpoint[0].anchors[0].stream_word == 2


def test_occurrence_index_disambiguates_a_repeated_word():
    doc = _parse(_block('Spine line  @on Marcus "all"#2', "all I did, all I said"))
    assert doc.counterpoint[0].anchors[0].stream_word == 3


# -- refusals: every one at parse time, naming the problem ---------------- #


def _refused(text: str) -> str:
    with pytest.raises(LyricsError) as exc_info:
        _parse(text)
    return str(exc_info.value)


def test_anchor_outside_a_block_is_refused():
    message = _refused('[Dianne]\nA plain line  @on Marcus "word"\n')
    assert "@on" in message and "simultaneously" in message


def test_anchor_naming_an_unknown_character_is_refused():
    message = _refused(_block('Spine  @on Ghost "word"', "a word"))
    assert "Ghost" in message


def test_anchor_naming_a_cast_member_who_is_not_a_strand_here_is_refused():
    message = _refused(_block('Spine  @on Rex "word"', "a word"))
    assert "Rex" in message and "strand" in message


def test_anchor_naming_its_own_strand_is_refused():
    message = _refused(_block('Spine  @on Dianne & Marcus "Spine"', "a word"))
    assert "own" in message


def test_anchor_word_not_in_the_strand_is_refused():
    message = _refused(_block('Spine  @on Marcus "absent"', "a word"))
    assert "absent" in message


def test_ambiguous_anchor_word_requires_an_occurrence_index():
    message = _refused(_block('Spine  @on Marcus "all"', "all I did, all I said"))
    assert "#2" in message or "occurrence" in message


def test_occurrence_index_past_the_last_occurrence_is_refused():
    message = _refused(_block('Spine  @on Marcus "all"#3', "all I did, all I said"))
    assert "all" in message


def test_syllables_without_a_marked_one_are_refused():
    message = _refused(_block('Spine  @on Marcus "con|fess|ion"', "a confession"))
    assert "[" in message


def test_more_than_one_marked_syllable_is_refused():
    message = _refused(_block('Spine  @on Marcus "[con]|[fess]|ion"', "a confession"))
    assert "one" in message


def test_syllables_that_do_not_spell_the_word_are_refused():
    message = _refused(_block('Spine  @on Marcus "con|[fush]|ion"', "a confession"))
    assert "confushion" in message or "con|[fush]|ion" in message


def test_malformed_anchor_is_refused_not_read_as_lyrics():
    message = _refused(_block("Spine  @on Marcus word-without-quotes", "a word"))
    assert "@on" in message


def test_anchor_with_no_lyric_before_it_is_refused():
    message = _refused(_block('@on Marcus "word"', "a word"))
    assert "@on" in message


def test_two_counterpoint_strands_cannot_anchor_to_each_other():
    text = (
        "[simultaneously]\n"
        "[Dianne]\nSpine words\n"
        "[Marcus]\nfirst under\n"
        '[Rex]\nsecond under  @on Marcus "first"\n'
        "[/simultaneously]\n"
    )
    message = _refused(text)
    assert "spine" in message


def test_ambiguous_strand_is_refused_when_two_sub_blocks_share_a_tag():
    text = (
        "[simultaneously]\n"
        '[Dianne]\nSpine words  @on Marcus "under"\n'
        "[Marcus]\nfirst under\n"
        "[Marcus]\nsecond under\n"
        "[/simultaneously]\n"
    )
    message = _refused(text)
    assert "Marcus" in message


def test_directive_check_runs_on_the_lyric_part_of_an_anchored_line():
    # Stripping the annotation first means a header hiding in front of one is
    # still refused as a header (#106), not waved through by the trailing text.
    message = _refused(_block('Chorus  @on Marcus "word"', "a word"))
    assert "section header" in message
