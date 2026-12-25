"""Synthetic expectations transcribed by hand from released AbleSet docs.

No set export or hardware is used. The fixture table is independent of the parser.
"""

import ast
import dataclasses
import json
import math
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from music_video_maker.ableset import (
    parse_locator,
    structure_locators,
    sung_spans,
    tagged_spans,
    to_marker_track,
)
from music_video_maker.markers import Marker, MarkerTrack

FIXTURES = Path(__file__).parent / "fixtures" / "ableset" / "notation.json"
CASES = json.loads(FIXTURES.read_text())["cases"]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["text"])
def test_released_documentation_examples(case):
    result = dataclasses.asdict(parse_locator(case["text"]))
    assert result["original"] == case["text"]
    assert not result["warnings"]
    for field, expected in case["expected"].items():
        assert result[field] == (tuple(expected) if isinstance(expected, list) else expected)


@pytest.mark.parametrize("flag", ["+LOOP", "+LOOP:4", "+LOOPFULL", "+SKIP", "+END"])
def test_documented_flag_tokens_on_synthetic_sections(flag):
    result = parse_locator(f"> Part {flag}")
    assert (result.kind, result.name, result.flags) == ("section", "Part", (flag,))
    assert not result.warnings


def test_transition_to_song_end_is_metadata_on_content():
    result = parse_locator("> Last >>> SONG END")
    assert (result.kind, result.name, result.transition) == ("section", "Last", "SONG END")


def test_metadata_is_separate_and_tags_deduplicate_case_insensitively():
    result = parse_locator("> Part {Key: C} #Example #EXAMPLE [3:20] [red] +LOOP:4")
    assert result.name == "Part"
    assert result.description == "Key: C"
    assert result.tags == ("Example",)
    assert result.duration_seconds == 200
    assert result.colour == "red"
    assert result.flags == ("+LOOP:4",)


def test_transition_characters_inside_description_remain_description_text():
    result = parse_locator("> Verse {Cue >>> next, #literal +literal [blue]}")
    assert result.kind == "section"
    assert result.name == "Verse"
    assert result.description == "Cue >>> next, #literal +literal [blue]"
    assert result.transition is None
    assert not result.tags and not result.flags and result.colour is None
    assert not result.warnings


@pytest.mark.parametrize(
    "text",
    [
        "Song [broken [blue]]",
        "Song {broken {Key} text}",
        "Song [broken #literal +LOOP",
        "Song {broken >>> cue",
    ],
)
def test_malformed_annotation_is_preserved_whole_without_parsing_inner_tokens(text):
    result = parse_locator(text)
    assert result.name == text
    assert result.description is None and result.colour is None
    assert result.transition is None
    assert not result.tags and not result.flags
    assert result.warnings


@pytest.mark.parametrize(
    "text", ["Song {broken", "Song [not-a-colour]", "Song +FUTURE", ">>> Part"]
)
def test_unknown_fragments_remain_visible_with_warning(text):
    result = parse_locator(text)
    assert result.warnings
    assert result.original == text
    assert any(
        fragment in result.name for fragment in ("{broken", "[not-a-colour]", "+FUTURE", ">>>")
    )


def test_clyphx_ambiguity_preserved_per_owner_answer_q125_1():
    text = "[STOP] SETSTOP; MIDI NOTE 3 1 127;"
    result = parse_locator(text)
    assert result.name == text
    assert result.kind == "unrecognised"
    assert result.other_brackets == ("STOP",)
    assert result.warnings


@pytest.mark.parametrize("text", ["Song [blue] [red]", "Song [1:00] [2:00]", "Song {A} {B}"])
def test_duplicate_scalar_metadata_is_not_resolved_by_guessing(text):
    result = parse_locator(text)
    assert result.name == text
    assert result.warnings
    assert result.description is result.duration_seconds is result.colour is None


def test_non_latin_emoji_and_internal_whitespace_are_preserved():
    assert parse_locator("  雨  🎶  ").name == "雨  🎶"


def test_empty_name_keeps_kind_and_warns():
    result = parse_locator("> +LOOP")
    assert result.kind == "section"
    assert result.name == ""
    assert result.warnings


def test_empty_ignored_locator_warns():
    result = parse_locator("*")
    assert result.kind == "ignored"
    assert result.name == ""
    assert result.warnings


def test_marker_producer_refuses_empty_names_instead_of_inventing_labels():
    structured = structure_locators([Marker(0, "> +LOOP"), Marker(1, "+LOOP")], end_time=3)
    with pytest.raises(ValueError):
        to_marker_track(structured)


@settings(max_examples=500, derandomize=True)
@given(st.text())
def test_any_string_is_preserved_and_never_raises(text):
    result = parse_locator(text)
    assert result.original == text
    assert isinstance(result.warnings, tuple)


@pytest.mark.parametrize("text", ["Song [" + "9" * 5000 + ":00]", "Song +LOOP:" + "9" * 5000])
def test_oversized_numeric_annotations_are_preserved_and_warned(text):
    result = parse_locator(text)
    assert result.name == text
    assert result.warnings


def test_parser_module_has_no_io_dependencies():
    import music_video_maker.ableset as module

    tree = ast.parse(Path(module.__file__).read_text())
    imports = {
        node.module.split(".")[0] if isinstance(node, ast.ImportFrom) else alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }
    assert not imports & {"socket", "requests", "subprocess", "pathlib", "urllib", "http"}


def test_three_song_arrangement_with_dotted_song_stop_ignored_and_gap():
    markers = MarkerTrack(
        tuple(
            Marker(t, name)
            for t, name in [
                (0, "One"),
                (2, "> Verse #Example"),
                (5, "* note"),
                (8, ">> Chorus"),
                (10, "STOP"),
                (12, "> Orphan"),
                (15, ". Two"),
                (18, "> Verse #EXAMPLE"),
                (25, "SONG END"),
                (30, "Three"),
                (32, "> Outro"),
            ]
        ),
        source="synthetic",
    )
    result = structure_locators(markers, end_time=40)
    assert [(s.name, s.start, s.end, s.stop_before) for s in result.songs] == [
        ("One", 0, 10, False),
        ("Two", 15, 25, True),
        ("Three", 30, 40, False),
    ]
    assert [
        [(s.name, s.start, s.end, s.quick_jump) for s in song.sections] for song in result.songs
    ] == [
        [("Verse", 2, 8, False), ("Chorus", 8, 10, True)],
        [("Verse", 18, 25, False)],
        [("Outro", 32, 40, False)],
    ]
    assert [p.time for p in result.ignored] == [5]
    assert [p.time for p in result.orphans] == [12]
    assert result.warnings
    assert [(c.time, c.instruction) for c in result.controls] == [
        (10, "STOP"),
        (15, "stop_before"),
        (25, "SONG END"),
    ]
    assert tagged_spans(result, "example") == ((2, 8), (18, 25))
    assert tagged_spans(result, "EXAMPLE") == ((2, 8), (18, 25))
    assert tagged_spans(result, "missing") == ()
    clean = to_marker_track(result)
    assert clean.labels == ("One", "Verse", "Chorus", "Two", "Verse", "Three", "Outro")


def test_playback_flags_transitions_and_duration_do_not_recut_arrangement():
    result = structure_locators(
        [
            Marker(t, s)
            for t, s in [
                (0, "Song [0:01]"),
                (5, "> Intro +LOOP:4 >>> Verse"),
                (10, "> Verse +PAUSE"),
                (15, "> Loop +END"),
                (20, "> Chorus +SKIP"),
                (25, "> Outro >>> SONG END"),
                (30, "SONG END"),
            ]
        ],
        end_time=40,
    )
    song = result.songs[0]
    assert (song.start, song.end, song.locator.duration_seconds) == (0, 30, 1)
    assert [(s.name, s.start, s.end) for s in song.sections] == [
        ("Intro", 5, 10),
        ("Verse", 10, 15),
        ("Loop", 15, 20),
        ("Chorus", 20, 25),
        ("Outro", 25, 30),
    ]
    assert [c.instruction for c in result.controls] == [
        "+LOOP:4",
        ">>> Verse",
        "+PAUSE",
        "+END",
        "+SKIP",
        ">>> SONG END",
        "SONG END",
    ]


def test_non_song_kept_in_arrangement_but_not_song_count():
    result = structure_locators(
        [
            Marker(0, "One"),
            Marker(10, "Interlude [nosong]"),
            Marker(12, "> Utility"),
            Marker(20, "Two"),
        ],
        end_time=30,
    )
    assert len(result.songs) == 2
    assert [(s.name, s.start, s.end) for s in result.non_songs] == [("Interlude", 10, 20)]
    assert result.non_songs[0].sections[0].end == 20


def test_autostop_ends_song_and_dotted_next_song_is_retained():
    result = structure_locators(
        [
            Marker(0, "One"),
            Marker(10, "AUTOSTOP +STAY"),
            Marker(20, ". Two"),
        ],
        end_time=30,
    )
    assert [(s.name, s.start, s.end) for s in result.songs] == [("One", 0, 10), ("Two", 20, 30)]


def test_orphan_sections_are_not_attached_to_guessed_song():
    result = structure_locators([Marker(0, "> Intro"), Marker(5, "Song")], end_time=10)
    assert len(result.orphans) == 1
    assert not result.songs[0].sections


def test_unrecognised_locator_does_not_become_guessed_song():
    result = structure_locators([Marker(0, "Song"), Marker(5, "[X] ACTION;")], end_time=10)
    assert len(result.songs) == 1
    assert len(result.unrecognised) == 1
    assert result.songs[0].end == 10
    assert result.warnings


@pytest.mark.parametrize(
    "end_time,markers",
    [
        (math.inf, []),
        (math.nan, []),
        (-1, []),
        (5, [Marker(math.nan, "A")]),
        (5, [Marker(-1, "A")]),
        (5, [Marker(6, "A")]),
        (5, [Marker(0, "A"), Marker(0, "B")]),
    ],
)
def test_invalid_timeline_is_refused_without_inventing_boundaries(end_time, markers):
    with pytest.raises(ValueError):
        structure_locators(markers, end_time=end_time)


def test_empty_and_unordered_inputs():
    assert not structure_locators([], end_time=0).entries
    result = structure_locators([Marker(5, "B"), Marker(0, "A")], end_time=10)
    assert [s.name for s in result.songs] == ["A", "B"]


def test_withdrawn_prefix_remains_a_song_and_warns():
    result = parse_locator("Sing: Verse 1")
    assert (result.kind, result.name) == ("song", "Sing: Verse 1")
    assert any("withdrawn" in message.lower() for message in result.warnings)


def test_default_ableton_reader_names_stay_verbatim():
    from music_video_maker.ableton import read_ableton_locators

    path = Path(__file__).parent / "fixtures" / "markers" / "synthetic_live_set.als.xml"
    assert read_ableton_locators(path).labels == ("Count-in", "Intro", "Verse 1", "Chorus 1, first")


def test_structure_is_the_same_in_beats_as_in_seconds():
    """Any one consistent unit works: at 120 BPM, beats are seconds times two."""
    named = [(0, "One"), (2, "> Verse"), (8, ">> Chorus"), (10, "STOP"), (15, ". Two")]
    seconds = structure_locators([Marker(t, n) for t, n in named], end_time=20)
    beats = structure_locators([Marker(t * 2, n) for t, n in named], end_time=40)

    def shape(result, scale):
        return [
            (
                song.name,
                song.start * scale,
                song.end * scale,
                [(s.name, s.start * scale, s.end * scale) for s in song.sections],
            )
            for song in result.entries
        ] + [(c.instruction, c.time * scale) for c in result.controls]

    assert shape(beats, 1) == shape(seconds, 2)
    assert beats.songs[1].start == 30


# --------------------------------------------------------------------------- #
# Sung sections: the `#sing` tag (Q125-2). Synthetic notation, no real set.
# --------------------------------------------------------------------------- #


def _sung(named, **kwargs):
    """(start, end, names) per span, which is most of what these tests ask."""
    spans = sung_spans([Marker(t, name) for t, name in named], **kwargs)
    return [(s.start, s.end, s.names) for s in spans]


def test_a_tagged_section_is_sung_until_the_next_section_and_untagged_ones_are_not():
    named = [(0, "Song"), (4, "> Intro"), (8, "> Verse 1 #sing"), (24, "> Solo #loud")]
    assert _sung(named, end_time=40) == [(8, 24, ("Verse 1",))]


def test_adjacent_sung_sections_merge_and_separated_ones_do_not():
    named = [
        (0, "Song"),
        (8, "> Verse 1 #sing"),
        (24, ">> Chorus #sing"),
        (32, "> Solo"),
        (40, "> Verse 2 #sing"),
        (50, "SONG END"),
    ]
    assert _sung(named) == [(8, 32, ("Verse 1", "Chorus")), (40, 50, ("Verse 2",))]


def test_a_last_sung_section_runs_to_the_known_track_end():
    assert _sung([(0, "Song"), (8, "> Verse #sing")], end_time=30) == [(8, 30, ("Verse",))]


@pytest.mark.parametrize("trailing", [[], [(20, "* note")], [(20, "[X] ACTION;")]])
def test_a_last_sung_section_with_no_known_end_is_open_not_guessed(trailing):
    """A trailing locator that ends nothing must not be mistaken for the end."""
    named = [(0, "Song"), (8, "> Verse #sing"), (12, "> Chorus #sing"), *trailing]
    (span,) = sung_spans([Marker(t, name) for t, name in named])
    assert (span.start, span.end, span.end_in_song) == (8, None, None)
    assert span.names == ("Verse", "Chorus")


@pytest.mark.parametrize("tag", ["#sing", "#Sing", "#SING"])
def test_the_sung_tag_ignores_case(tag):
    assert _sung([(0, "Song"), (8, f"> Verse {tag}")], end_time=9) == [(8, 9, ("Verse",))]


@pytest.mark.parametrize("tag", ["#singer", "#sing-along", "sing", "{#sing}"])
def test_only_the_whole_tag_counts(tag):
    assert _sung([(0, "Song"), (8, f"> Verse {tag}")], end_time=9) == []


def test_the_withdrawn_prefix_is_not_sung_and_still_warns(caplog):
    assert _sung([(0, "Song"), (8, "Sing: Verse 1")], end_time=30) == []
    assert "withdrawn sing:" in caplog.text.lower()


def test_an_ignored_locator_neither_starts_nor_ends_a_sung_span():
    named = [(0, "Song"), (4, "* > Old #sing"), (8, "> Verse #sing"), (12, "* note")]
    assert _sung(named, end_time=30) == [(8, 30, ("Verse",))]


@pytest.mark.parametrize("stop", ["STOP", "AUTOSTOP", "SONG END", "Next song", "Break [nosong]"])
def test_a_stop_or_a_new_song_ends_a_sung_span(stop):
    named = [(0, "Song"), (8, "> Verse #sing"), (20, stop)]
    assert _sung(named) == _sung(named, end_time=30) == [(8, 20, ("Verse",))]


def test_spans_carry_their_song_and_times_relative_to_it():
    named = [(0, "One"), (8, "> Verse #sing"), (20, "Two"), (25, "> Verse #sing"), (31, "STOP")]
    first, second = sung_spans([Marker(t, name) for t, name in named])
    assert (first.song, first.start_in_song, first.end_in_song) == ("One", 8, 20)
    assert (second.song, second.song_start) == ("Two", 20)
    assert (second.start, second.end) == (25, 31)
    assert (second.start_in_song, second.end_in_song) == (5, 11)


@pytest.mark.parametrize("rest", [[], [(8, "> Verse")]])
def test_the_tag_on_a_song_marks_nothing_and_says_so(rest, caplog):
    """Read literally it would mark only the stretch before the first section,
    usually the instrumental intro; read as the whole song it would swallow the
    solos. Neither is safe to assume, so it is reported instead."""
    assert _sung([(0, "Song #sing"), *rest], end_time=30) == []
    assert "'Song'" in caplog.text and "#sing" in caplog.text


def test_a_sung_section_outside_any_song_is_reported_not_silently_lost(caplog):
    assert _sung([(0, "> Verse #sing"), (8, "Song")], end_time=30) == []
    assert "orphan section 'Verse'" in caplog.text


def test_a_set_with_no_tags_or_no_locators_has_no_sung_spans():
    assert _sung([(0, "Song"), (8, "> Verse")]) == []
    assert _sung([]) == []


def test_sung_spans_come_straight_from_a_marker_track():
    track = MarkerTrack((Marker(0, "Song"), Marker(1, "> A #sing"), Marker(2, "STOP")), "synthetic")
    assert [(s.start, s.end) for s in sung_spans(track)] == [(1, 2)]


def test_a_track_end_before_the_last_locator_is_refused():
    with pytest.raises(ValueError):
        sung_spans([Marker(0, "Song"), Marker(8, "> Verse #sing")], end_time=5)
