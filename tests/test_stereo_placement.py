"""Tests for the #128 stereo placement report and per-singer pan split.

Offline and synthetic: every fixture is a pair of harmonic tones written by
the stdlib ``wave`` module, singer A's tone panned one way and singer B's the
other, so the expected balance in dB is known from the gains alone. No real
audio is committed. The pan-split tests need numpy (the ``[stereo]`` extra)
and skip without it; the refusal a machine without numpy gets is tested on
every interpreter.
"""

from __future__ import annotations

import json
import math
import struct
import sys
import wave
from array import array
from pathlib import Path

import pytest

from music_video_maker import stereo_placement as sp
from music_video_maker.contracts import AlignedSegment, AlignmentResult

RATE = 8000
FREQ_A = 220.0
FREQ_B = 330.0


def _tone(freq: float, t: float) -> float:
    # A few harmonics so the STFT sees a voice-like comb, not one bin.
    return 0.5 * math.sin(2 * math.pi * freq * t) + 0.2 * math.sin(4 * math.pi * freq * t)


def _stereo_samples(
    plan: list[tuple[float, float, tuple[float, float] | None, tuple[float, float] | None]],
) -> tuple[list[float], list[float]]:
    """``plan`` rows are (start, end, (gainL, gainR) for A or None, same for B)."""
    left: list[float] = []
    right: list[float] = []
    for start, end, gain_a, gain_b in plan:
        for n in range(int(start * RATE), int(end * RATE)):
            t = n / RATE
            a = _tone(FREQ_A, t)
            b = _tone(FREQ_B, t)
            lv = rv = 0.0
            if gain_a:
                lv += gain_a[0] * a
                rv += gain_a[1] * a
            if gain_b:
                lv += gain_b[0] * b
                rv += gain_b[1] * b
            left.append(lv)
            right.append(rv)
    return left, right


def _write_wav16(path: Path, left: list[float], right: list[float] | None = None) -> Path:
    channels = 1 if right is None else 2
    data = array("h")
    for i, lv in enumerate(left):
        data.append(int(max(-1.0, min(1.0, lv)) * 32767))
        if right is not None:
            data.append(int(max(-1.0, min(1.0, right[i])) * 32767))
    if sys.byteorder == "big":
        data.byteswap()
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(RATE)
        handle.writeframes(data.tobytes())
    return path


def _write_raw_wav(
    path: Path,
    fmt_tag: int,
    width: int,
    payload: bytes,
    channels: int = 2,
    extensible_subtag: int | None = None,
) -> Path:
    block = channels * width
    if extensible_subtag is None:
        fmt = struct.pack("<HHIIHH", fmt_tag, channels, RATE, RATE * block, block, width * 8)
    else:
        guid_tail = b"\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
        fmt = (
            struct.pack(
                "<HHIIHHHHI",
                0xFFFE,
                channels,
                RATE,
                RATE * block,
                block,
                width * 8,
                22,
                width * 8,
                3,
            )
            + struct.pack("<H", extensible_subtag)
            + guid_tail
        )
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt
    body += b"LIST" + struct.pack("<I", 4) + b"INFO"  # an unrelated chunk to skip
    body += b"data" + struct.pack("<I", len(payload)) + payload
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    return path


# A on the left (10.5 dB), B on the right (8 dB), then both at once.
GAIN_A = (1.0, 0.3)
GAIN_B = (0.4, 1.0)
DUET_PLAN = [
    (0.0, 1.0, GAIN_A, None),
    (1.0, 2.0, None, GAIN_B),
    (2.0, 3.0, GAIN_A, None),
    (3.0, 4.0, None, GAIN_B),
    (4.0, 6.0, GAIN_A, GAIN_B),
]


def _seg(index: int, start: float, end: float, *chars: str) -> AlignedSegment:
    return AlignedSegment(
        index=index,
        text="la",
        start=start,
        end=end,
        characters=tuple(chars),
        characters_authored=True,
    )


DUET_ALIGNMENT = AlignmentResult(
    segments=(
        _seg(0, 0.0, 1.0, "A"),
        _seg(1, 1.0, 2.0, "B"),
        _seg(2, 2.0, 3.0, "A"),
        _seg(3, 3.0, 4.0, "B"),
        _seg(4, 4.0, 6.0, "A", "B"),
    ),
    track_duration=6.0,
)


@pytest.fixture
def duet_wav(tmp_path: Path) -> Path:
    left, right = _stereo_samples(DUET_PLAN)
    return _write_wav16(tmp_path / "duet.wav", left, right)


# --------------------------------------------------------------------------- #
# WAV reading
# --------------------------------------------------------------------------- #


def test_read_wav_16bit(duet_wav: Path) -> None:
    audio = sp.read_wav(duet_wav)
    assert audio.sample_rate == RATE
    assert audio.channels == 2
    assert audio.frames == 6 * RATE
    assert audio.duration == pytest.approx(6.0)


@pytest.mark.parametrize(
    ("fmt_tag", "width", "subtag"),
    [
        (1, 3, None),
        (3, 4, None),
        (1, 4, None),
        (0xFFFE, 2, 1),
        (0xFFFE, 4, 3),
        (1, 1, None),
        (3, 8, None),
    ],
)
def test_read_wav_other_encodings_agree(
    tmp_path: Path, fmt_tag: int, width: int, subtag: int | None
) -> None:
    # Left = 0.5 * x, right = 0.25 * x: balance is +6.02 dB whatever the encoding.
    values = [math.sin(2 * math.pi * 200 * n / RATE) for n in range(RATE)]
    tag = subtag if subtag is not None else fmt_tag
    out = bytearray()
    for v in values:
        for g in (0.5, 0.25):
            x = v * g
            if tag == 3:
                out += struct.pack("<f" if width == 4 else "<d", x)
            elif width == 1:
                out += struct.pack("<B", int(x * 127) + 128)
            else:
                full = 2 ** (8 * width - 1) - 1
                out += int(x * full).to_bytes(width, "little", signed=True)
    path = _write_raw_wav(tmp_path / "x.wav", fmt_tag, width, bytes(out), extensible_subtag=subtag)
    audio = sp.read_wav(path)
    m = sp.measure(audio, [sp.Span(0.0, 1.0)])
    assert m.balance_db == pytest.approx(20 * math.log10(2), abs=0.15)
    assert m.correlation == pytest.approx(1.0, abs=1e-3)


def test_read_wav_refuses_non_riff(tmp_path: Path) -> None:
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"ID3 not a wav at all")
    with pytest.raises(sp.StereoPlacementError, match="not a RIFF/WAVE"):
        sp.read_wav(bad)


def test_read_wav_refuses_unknown_encoding(tmp_path: Path) -> None:
    path = _write_raw_wav(tmp_path / "alaw.wav", 6, 1, b"\x00\x00" * 10)
    with pytest.raises(sp.StereoPlacementError, match="encoding"):
        sp.read_wav(path)


def test_read_wav_refuses_missing_file(tmp_path: Path) -> None:
    with pytest.raises(sp.StereoPlacementError, match="could not read"):
        sp.read_wav(tmp_path / "nope.wav")


# --------------------------------------------------------------------------- #
# Measuring
# --------------------------------------------------------------------------- #


def test_measure_balance_and_correlation_from_gains(duet_wav: Path) -> None:
    audio = sp.read_wav(duet_wav)
    a = sp.measure(audio, [sp.Span(0.0, 1.0), sp.Span(2.0, 3.0)])
    assert a.balance_db == pytest.approx(20 * math.log10(1.0 / 0.3), abs=0.1)
    assert a.correlation == pytest.approx(1.0, abs=1e-3)  # one source: L is a scaled copy of R
    b = sp.measure(audio, [sp.Span(1.0, 2.0)])
    assert b.balance_db == pytest.approx(20 * math.log10(0.4 / 1.0), abs=0.1)
    both = sp.measure(audio, [sp.Span(4.0, 6.0)])
    # Two different sources panned apart decorrelate the channels.
    assert both.correlation < 0.8


def test_measure_clamps_spans_and_flags_silence(tmp_path: Path) -> None:
    left = [0.0] * RATE
    path = _write_wav16(tmp_path / "silent.wav", left, list(left))
    audio = sp.read_wav(path)
    m = sp.measure(audio, [sp.Span(0.5, 99.0)])
    assert m.silent
    assert m.seconds == pytest.approx(0.5)
    assert m.correlation is None


def test_measure_refuses_mono(tmp_path: Path) -> None:
    audio = sp.read_wav(_write_wav16(tmp_path / "mono.wav", [0.1] * RATE))
    with pytest.raises(sp.StereoPlacementError, match="2 channels"):
        sp.measure(audio, [sp.Span(0.0, 1.0)])


# --------------------------------------------------------------------------- #
# Spans from an alignment
# --------------------------------------------------------------------------- #


def test_solo_spans_take_only_single_singer_segments() -> None:
    spans = sp.solo_spans(DUET_ALIGNMENT)
    assert spans == {
        "A": [sp.Span(0.0, 1.0), sp.Span(2.0, 3.0)],
        "B": [sp.Span(1.0, 2.0), sp.Span(3.0, 4.0)],
    }
    assert sp.shared_spans(DUET_ALIGNMENT) == [sp.Span(4.0, 6.0)]


def test_parse_span_arguments() -> None:
    assert sp.parse_singer_span("singer A=1.5-2.25") == ("singer A", sp.Span(1.5, 2.25))
    assert sp.parse_window("2:08-2:45") == sp.Span(128.0, 165.0)
    assert sp.parse_window("10-12.5") == sp.Span(10.0, 12.5)
    for bad in ("A", "A=3-1", "A=x-2", "=1-2"):
        with pytest.raises(sp.StereoPlacementError):
            sp.parse_singer_span(bad)
    with pytest.raises(sp.StereoPlacementError):
        sp.parse_window("5")


def test_load_alignment_json_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "cache.json"
    path.write_text(
        json.dumps(
            {
                "segments": [
                    {
                        "index": 0,
                        "text": "x",
                        "start": 0.0,
                        "end": 1.0,
                        "words": [],
                        "characters": ["A"],
                        "characters_authored": True,
                    },
                    {"index": 1, "text": "y", "start": 1.0, "end": 2.0, "characters": ["A", "B"]},
                ],
                "track_duration": 6.0,
            }
        )
    )
    result = sp.load_alignment_json(path)
    assert result.track_duration == 6.0
    assert result.segments[1].characters == ("A", "B")
    assert sp.solo_spans(result) == {"A": [sp.Span(0.0, 1.0)]}


@pytest.mark.parametrize("text", ["not json", '{"segments": 3}', '{"segments": [{"start": 1}]}'])
def test_load_alignment_json_refuses_malformed(tmp_path: Path, text: str) -> None:
    path = tmp_path / "cache.json"
    path.write_text(text)
    with pytest.raises(sp.StereoPlacementError):
        sp.load_alignment_json(path)


# --------------------------------------------------------------------------- #
# The report and its verdict
# --------------------------------------------------------------------------- #


def test_report_separated_duet(duet_wav: Path) -> None:
    report = sp.report_from_alignment(duet_wav, DUET_ALIGNMENT)
    assert report.separated, report.reasons
    assert report.side_of("A") == "left"
    assert report.side_of("B") == "right"
    a = report.singer("A")
    assert a.balance_db == pytest.approx(10.46, abs=0.1)
    assert a.consistency == pytest.approx(1.0)
    assert len(a.spans) == 2
    assert report.shared is not None and report.shared.correlation < 0.8
    assert "n=1" in sp.format_report(report)
    assert report.to_dict()["separated"] is True


def test_report_not_separated_when_both_centred(tmp_path: Path) -> None:
    centre = (1.0, 1.0)
    left, right = _stereo_samples([(0, 1, centre, None), (1, 2, None, centre)])
    path = _write_wav16(tmp_path / "c.wav", left, right)
    report = sp.placement_report(path, {"A": [sp.Span(0, 1)], "B": [sp.Span(1, 2)]})
    assert not report.separated
    assert report.side_of("A") == "centre"
    assert any("centre" in r for r in report.reasons)


def test_report_not_separated_when_same_side(tmp_path: Path) -> None:
    left, right = _stereo_samples([(0, 1, GAIN_A, None), (1, 2, None, (1.0, 0.4))])
    path = _write_wav16(tmp_path / "s.wav", left, right)
    report = sp.placement_report(path, {"A": [sp.Span(0, 1)], "B": [sp.Span(1, 2)]})
    assert not report.separated
    assert any("same side" in r for r in report.reasons)


def test_report_not_separated_when_inconsistent(tmp_path: Path) -> None:
    # A wanders: louder left in two spans, louder right in two -- the aggregate
    # may still lean one way, but a mask by position would split A in half.
    swapped = (GAIN_A[1], GAIN_A[0])
    plan = [
        (0, 1, GAIN_A, None),
        (1, 2, swapped, None),
        (2, 3, GAIN_A, None),
        (3, 4, (0.35, 1.0), None),
        (4, 5, None, GAIN_B),
    ]
    left, right = _stereo_samples(plan)
    path = _write_wav16(tmp_path / "w.wav", left, right)
    report = sp.placement_report(
        path, {"A": [sp.Span(i, i + 1) for i in range(4)], "B": [sp.Span(4, 5)]}
    )
    assert not report.separated
    assert report.singer("A").consistency < sp.CONSISTENCY_MIN
    assert any("consistent" in r for r in report.reasons)


def test_report_needs_two_singers(duet_wav: Path) -> None:
    report = sp.placement_report(duet_wav, {"A": [sp.Span(0, 1)]})
    assert not report.separated
    assert any("two singers" in r for r in report.reasons)


def test_report_three_singers_cannot_split_two_ways(duet_wav: Path) -> None:
    report = sp.placement_report(
        duet_wav, {"A": [sp.Span(0, 1)], "B": [sp.Span(1, 2)], "C": [sp.Span(2, 3)]}
    )
    assert not report.separated
    assert any("more than two" in r for r in report.reasons)


def test_report_silent_singer_is_not_measured(tmp_path: Path) -> None:
    left, right = _stereo_samples([(0, 1, GAIN_A, None), (1, 2, None, None)])
    path = _write_wav16(tmp_path / "q.wav", left, right)
    report = sp.placement_report(path, {"A": [sp.Span(0, 1)], "B": [sp.Span(1, 2)]})
    assert not report.separated
    assert report.side_of("B") is None
    assert any("B" in r and "silent" in r for r in report.reasons)


def test_report_on_mono_file_is_a_verdict_not_a_crash(tmp_path: Path) -> None:
    path = _write_wav16(tmp_path / "mono.wav", [0.1] * RATE)
    report = sp.placement_report(path, {"A": [sp.Span(0, 0.5)], "B": [sp.Span(0.5, 1)]})
    assert not report.separated
    assert any("not stereo" in r for r in report.reasons)
    assert "not stereo" in sp.format_report(report)


def test_report_sections_are_measured(duet_wav: Path) -> None:
    report = sp.report_from_alignment(duet_wav, DUET_ALIGNMENT, sections=[sp.Span(4.0, 6.0)])
    assert len(report.sections) == 1
    span, m = report.sections[0]
    assert span == sp.Span(4.0, 6.0)
    assert m.correlation < 0.8


# --------------------------------------------------------------------------- #
# The pan split
# --------------------------------------------------------------------------- #


def _tone_power(samples, freq: float, rate: int) -> float:
    np = pytest.importorskip("numpy")
    x = np.asarray(samples, dtype=np.float64)
    t = np.arange(len(x)) / rate
    return float(abs(np.sum(x * np.exp(-2j * np.pi * freq * t))) ** 2)


def test_pan_split_isolates_each_singer_on_the_two_voice_span(
    duet_wav: Path, tmp_path: Path
) -> None:
    pytest.importorskip("numpy")
    report = sp.report_from_alignment(duet_wav, DUET_ALIGNMENT)
    out = tmp_path / "out"
    stems = sp.pan_split(duet_wav, report, out, window=sp.Span(4.0, 6.0))
    assert set(stems) == {"A", "B"}
    assert stems["A"].name == "A.left.wav"
    for singer, own, other in (("A", FREQ_A, FREQ_B), ("B", FREQ_B, FREQ_A)):
        stem = sp.read_wav(stems[singer])
        assert stem.channels == 1
        assert stem.sample_rate == RATE
        assert stem.frames == 2 * RATE
        samples = stem.channel(0, 0, stem.frames)
        # The other singer is at least 20 dB down in this singer's stem.
        ratio = _tone_power(samples, own, RATE) / max(_tone_power(samples, other, RATE), 1e-12)
        assert 10 * math.log10(ratio) > 20, singer


def test_pan_split_whole_file_keeps_length(duet_wav: Path, tmp_path: Path) -> None:
    pytest.importorskip("numpy")
    report = sp.report_from_alignment(duet_wav, DUET_ALIGNMENT)
    stems = sp.pan_split(duet_wav, report, tmp_path / "o", threshold=0.6, edge=0.1)
    assert sp.read_wav(stems["B"]).frames == 6 * RATE


def test_pan_split_refuses_when_not_separated(tmp_path: Path, duet_wav: Path) -> None:
    report = sp.placement_report(duet_wav, {"A": [sp.Span(0, 1)]})
    with pytest.raises(sp.StereoPlacementError, match="not separated"):
        sp.pan_split(duet_wav, report, tmp_path / "o")


@pytest.mark.parametrize(("threshold", "edge"), [(0.5, 0.05), (1.0, 0.05), (0.7, 0.0), (0.7, 0.5)])
def test_pan_split_refuses_bad_parameters(
    duet_wav: Path, tmp_path: Path, threshold: float, edge: float
) -> None:
    report = sp.report_from_alignment(duet_wav, DUET_ALIGNMENT)
    with pytest.raises(sp.StereoPlacementError, match="threshold|edge"):
        sp.pan_split(duet_wav, report, tmp_path / "o", threshold=threshold, edge=edge)


def test_pan_split_without_numpy_names_the_extra(
    duet_wav: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report = sp.report_from_alignment(duet_wav, DUET_ALIGNMENT)
    monkeypatch.setitem(sys.modules, "numpy", None)
    with pytest.raises(sp.StereoPlacementError, match=r"\.\[stereo\]"):
        sp.pan_split(duet_wav, report, tmp_path / "o")


def test_pan_split_refuses_a_different_file_than_the_report(duet_wav: Path, tmp_path: Path) -> None:
    report = sp.report_from_alignment(duet_wav, DUET_ALIGNMENT)
    other = tmp_path / "other.wav"
    other.write_bytes(duet_wav.read_bytes())
    with pytest.raises(sp.StereoPlacementError, match="report was measured on"):
        sp.pan_split(other, report, tmp_path / "o")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def _alignment_file(tmp_path: Path) -> Path:
    path = tmp_path / "alignment.json"
    path.write_text(
        json.dumps(
            {
                "segments": [
                    {
                        "index": s.index,
                        "text": s.text,
                        "start": s.start,
                        "end": s.end,
                        "characters": list(s.characters),
                    }
                    for s in DUET_ALIGNMENT.segments
                ],
                "track_duration": 6.0,
            }
        )
    )
    return path


def test_cli_report(duet_wav: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_json = tmp_path / "report.json"
    code = sp.main(
        [
            "report",
            "--stereo",
            str(duet_wav),
            "--alignment",
            str(_alignment_file(tmp_path)),
            "--section",
            "4-6",
            "--json",
            str(out_json),
        ]
    )
    assert code == 0
    text = capsys.readouterr().out
    assert "SEPARATED" in text
    assert str(duet_wav) in text  # provenance: the file actually opened
    payload = json.loads(out_json.read_text())
    assert payload["separated"] is True
    assert {s["singer"] for s in payload["singers"]} == {"A", "B"}


def test_cli_report_explicit_spans_only(duet_wav: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = sp.main(["report", "--stereo", str(duet_wav), "--span", "A=0-1", "--span", "B=1-2"])
    assert code == 0
    assert "SEPARATED" in capsys.readouterr().out


def test_cli_report_not_separated_exits_one(
    duet_wav: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert sp.main(["report", "--stereo", str(duet_wav), "--span", "A=0-1"]) == 1
    assert "NOT SEPARATED" in capsys.readouterr().out


def test_cli_needs_spans(duet_wav: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert sp.main(["report", "--stereo", str(duet_wav)]) == 2
    assert "--alignment or --span" in capsys.readouterr().err


def test_cli_error_is_a_message_not_a_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert sp.main(["report", "--stereo", str(tmp_path / "missing.wav"), "--span", "A=0-1"]) == 2
    assert "could not read" in capsys.readouterr().err


def test_cli_split(duet_wav: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("numpy")
    out = tmp_path / "stems"
    code = sp.main(
        [
            "split",
            "--stereo",
            str(duet_wav),
            "--alignment",
            str(_alignment_file(tmp_path)),
            "--out-dir",
            str(out),
            "--window",
            "4-6",
            "--threshold",
            "0.7",
        ]
    )
    assert code == 0
    assert (out / "A.left.wav").exists() and (out / "B.right.wav").exists()
    assert "B.right.wav" in capsys.readouterr().out


def test_cli_split_refused_when_not_separated(
    duet_wav: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "stems"
    code = sp.main(["split", "--stereo", str(duet_wav), "--span", "A=0-1", "--out-dir", str(out)])
    assert code == 1
    captured = capsys.readouterr()
    assert "not separated" in captured.err
    assert not out.exists()


def test_safe_stem_name() -> None:
    assert sp.stem_filename("singer A/../x", "left") == "singer_A_.._x.left.wav"


# --------------------------------------------------------------------------- #
# --within: placement measured near the part to be split
# --------------------------------------------------------------------------- #


def _drifting_wav(tmp_path: Path) -> Path:
    # B sits right for the first half, then moves left: over the whole file B
    # is inconsistent, within the first half it is cleanly right.
    plan = DUET_PLAN + [(6.0, 7.0, None, GAIN_A), (7.0, 8.0, None, GAIN_A)]
    left, right = _stereo_samples(plan)
    return _write_wav16(tmp_path / "drift.wav", left, right)


DRIFT_SPANS = {
    "A": [sp.Span(0, 1), sp.Span(2, 3)],
    "B": [sp.Span(1, 2), sp.Span(3, 4), sp.Span(6, 7), sp.Span(7, 8)],
}


def test_within_restricts_and_clips_spans(tmp_path: Path) -> None:
    path = _drifting_wav(tmp_path)
    whole = sp.placement_report(path, DRIFT_SPANS)
    assert not whole.separated
    near = sp.placement_report(path, DRIFT_SPANS, shared=[sp.Span(4, 6.5)], within=sp.Span(0, 6.0))
    assert near.separated, near.reasons
    assert [s for s, _ in near.singer("B").spans] == [sp.Span(1, 2), sp.Span(3, 4)]
    assert near.shared is not None and near.shared.seconds == pytest.approx(2.0)
    assert near.within == sp.Span(0, 6.0)
    assert near.to_dict()["within"] == {"start": 0, "end": 6.0}
    assert "within [0-6]" in sp.format_report(near)
    clipped = sp.placement_report(path, DRIFT_SPANS, within=sp.Span(0, 6.5))
    assert [s for s, _ in clipped.singer("B").spans][-1] == sp.Span(6, 6.5)


def test_report_lists_spans_that_disagree(tmp_path: Path) -> None:
    report = sp.placement_report(_drifting_wav(tmp_path), DRIFT_SPANS)
    text = sp.format_report(report)
    assert "spans off their singer's side" in text
    # Whichever half B's pooled balance leans away from is listed, and A is not.
    halves = (("[6-7]" in text and "[7-8]" in text), ("[1-2]" in text and "[3-4]" in text))
    assert any(halves) and not all(halves)
    assert "[0-1]" not in text


def test_cli_within(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _drifting_wav(tmp_path)
    args = ["report", "--stereo", str(path)]
    for name, spans in DRIFT_SPANS.items():
        args += [a for s in spans for a in ("--span", f"{name}={s.start:g}-{s.end:g}")]
    assert sp.main(args) == 1
    assert sp.main(args + ["--within", "0-6"]) == 0
    assert "SEPARATED" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# Voice identity per window (#128 item 3), with a fake embedder
# --------------------------------------------------------------------------- #


def _goertzel_embedder(samples, rate):
    """Stand-in for the speaker model: energy at each fixture singer's pitch."""
    out = []
    for freq in (FREQ_A, FREQ_B):
        w = 2 * math.pi * freq / rate
        re_ = sum(x * math.cos(w * n) for n, x in enumerate(samples))
        im_ = sum(x * math.sin(w * n) for n, x in enumerate(samples))
        out.append(math.hypot(re_, im_))
    return out


# DUET_PLAN, then A's voice again at 6-7 but tagged B (a wrong tag), and a
# second B-only line at 7-8 so B keeps references when 6-7 is held out.
ID_PLAN = DUET_PLAN + [(6.0, 7.0, GAIN_A, None), (7.0, 8.0, None, GAIN_B)]
ID_ALIGNMENT = AlignmentResult(
    segments=DUET_ALIGNMENT.segments + (_seg(5, 6.0, 7.0, "B"), _seg(6, 7.0, 8.0, "B")),
    track_duration=8.0,
)


@pytest.fixture
def id_wav(tmp_path: Path) -> Path:
    left, right = _stereo_samples(ID_PLAN)
    return _write_wav16(tmp_path / "id.wav", left, right)


def test_identity_flags_the_tag_the_audio_contradicts(id_wav: Path) -> None:
    report = sp.identity_check(id_wav, ID_ALIGNMENT, _goertzel_embedder, window=0.5, hop=0.25)
    by_index = {s.index: s for s in report.segments}
    assert by_index[5].verdict == "contradicts"
    assert by_index[5].heard == "A"
    for i in (0, 1, 2, 3, 6):
        assert by_index[i].verdict == "agrees", by_index[i]
    assert by_index[4].verdict == "shared"
    assert by_index[4].shares and by_index[4].windows > 0  # shares only, no claim
    assert report.agreement() == {"A": (2, 2), "B": (3, 4)}
    assert [s.index for s in report.contradictions()] == [5]
    text = sp.format_identity(report)
    assert "contradicts" in text and "lightly processed" in text
    assert report.to_dict()["segments"][5]["verdict"] == "contradicts"


def test_identity_single_reference_is_undecided(id_wav: Path) -> None:
    only = AlignmentResult(
        segments=(_seg(0, 0.0, 1.0, "A"), _seg(1, 1.0, 2.0, "B"), _seg(2, 3.0, 4.0, "B")),
        track_duration=8.0,
    )
    report = sp.identity_check(id_wav, only, _goertzel_embedder, window=0.5, hop=0.25)
    assert report.segments[0].verdict == "no reference"


def test_identity_needs_two_singers(id_wav: Path) -> None:
    one = AlignmentResult(
        segments=(_seg(0, 0.0, 1.0, "A"), _seg(1, 2.0, 3.0, "A")), track_duration=8.0
    )
    with pytest.raises(sp.StereoPlacementError, match="two singers"):
        sp.identity_check(id_wav, one, _goertzel_embedder)


def test_identity_within_and_short_segments(id_wav: Path) -> None:
    report = sp.identity_check(
        id_wav, ID_ALIGNMENT, _goertzel_embedder, window=1.5, hop=1.0, within=sp.Span(0.0, 6.0)
    )
    # Segments are 1 s, shorter than the window: one window, clipped to the segment.
    assert {s.index for s in report.segments} == {0, 1, 2, 3, 4}
    assert all(s.verdict in ("agrees", "shared") for s in report.segments)


def test_identity_silent_segment_is_undecided(tmp_path: Path) -> None:
    left, right = _stereo_samples(DUET_PLAN + [(6.0, 7.0, None, None)])
    path = _write_wav16(tmp_path / "s.wav", left, right)
    al = AlignmentResult(
        segments=DUET_ALIGNMENT.segments + (_seg(5, 6.0, 7.0, "A"),), track_duration=7.0
    )
    report = sp.identity_check(path, al, _goertzel_embedder, window=0.5, hop=0.25)
    assert report.segments[-1].verdict == "undecided"


def test_cli_identity(id_wav: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    al = tmp_path / "al.json"
    al.write_text(
        json.dumps(
            {
                "segments": [
                    {
                        "index": s.index,
                        "text": s.text,
                        "start": s.start,
                        "end": s.end,
                        "characters": list(s.characters),
                    }
                    for s in ID_ALIGNMENT.segments
                ]
            }
        )
    )
    out_json = tmp_path / "id.json"
    code = sp.main(
        [
            "identity",
            "--stereo",
            str(id_wav),
            "--alignment",
            str(al),
            "--id-window",
            "0.5",
            "--id-hop",
            "0.25",
            "--json",
            str(out_json),
        ],
        embedder_factory=lambda: _goertzel_embedder,
    )
    assert code == 1  # a contradiction was found
    assert "contradicts" in capsys.readouterr().out
    assert json.loads(out_json.read_text())["segments"][5]["heard"] == "A"
    assert (
        sp.main(
            ["identity", "--stereo", str(id_wav), "--span", "A=0-1"],
            embedder_factory=lambda: _goertzel_embedder,
        )
        == 2
    )


def test_real_embedder_without_pyannote_names_the_extra() -> None:
    def missing():
        raise ImportError("no pyannote")

    with pytest.raises(sp.StereoPlacementError, match=r"\[diarize\]"):
        sp.pyannote_embedder(importer=missing)


def test_real_embedder_load_failure_is_a_refusal() -> None:
    class FakeModel:
        @staticmethod
        def from_pretrained(name, use_auth_token=None):
            raise OSError("connection refused")

    class FakeModule:
        Model = FakeModel
        Inference = object

    with pytest.raises(sp.StereoPlacementError, match="wespeaker"):
        sp.pyannote_embedder(importer=lambda: FakeModule, env={})


def test_module_import_pulls_in_nothing_heavy() -> None:
    import subprocess

    code = (
        "import sys, music_video_maker.stereo_placement; "
        "print([m for m in ('numpy', 'torch', 'pyannote') if m in sys.modules])"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


# --------------------------------------------------------------------------- #
# The --prepare seam: a report when it can be measured, a quiet no-op otherwise
# --------------------------------------------------------------------------- #


def _refuse_full_read(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(path):  # pragma: no cover - only reached on a regression
        raise AssertionError(f"read the whole file {path} on a path that must not")

    monkeypatch.setattr(sp, "read_wav", boom)


def test_wav_channels_reads_the_header_only(duet_wav: Path, tmp_path: Path) -> None:
    assert sp.wav_channels(duet_wav) == 2
    mono = _write_wav16(tmp_path / "mono.wav", [0.1] * 80)
    assert sp.wav_channels(mono) == 1
    ext = _write_raw_wav(tmp_path / "ext.wav", 0xFFFE, 2, b"\x00" * 8, extensible_subtag=1)
    assert sp.wav_channels(ext) == 2  # walks past the unrelated LIST chunk too
    with pytest.raises(sp.StereoPlacementError, match="RIFF"):
        sp.wav_channels(_write_raw_bytes(tmp_path / "x.wav", b"not a wav at all"))
    with pytest.raises(sp.StereoPlacementError, match="fmt"):
        sp.wav_channels(_write_raw_bytes(tmp_path / "y.wav", b"RIFF\x04\x00\x00\x00WAVE"))
    with pytest.raises(sp.StereoPlacementError, match="could not read"):
        sp.wav_channels(tmp_path / "missing.wav")


def _write_raw_bytes(path: Path, data: bytes) -> Path:
    path.write_bytes(data)
    return path


def test_prepare_placement_measures_a_stereo_duet(duet_wav: Path) -> None:
    report = sp.prepare_placement(duet_wav, DUET_ALIGNMENT)
    assert report is not None and report.separated
    assert report.side_of("A") == "left" and report.side_of("B") == "right"


def test_prepare_placement_without_a_stem_is_a_quiet_no_op(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level("DEBUG", logger=sp.logger.name):
        assert sp.prepare_placement(None, DUET_ALIGNMENT) is None
    assert all(r.levelname == "DEBUG" for r in caplog.records)
    assert len(caplog.records) <= 1


def test_prepare_placement_with_one_singer_never_opens_the_stem(
    duet_wav: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _refuse_full_read(monkeypatch)
    one = AlignmentResult(
        segments=(_seg(0, 0.0, 1.0, "A"), _seg(1, 2.0, 3.0, "A"), _seg(2, 4.0, 6.0, "A", "B")),
        track_duration=6.0,
    )
    with caplog.at_level("DEBUG", logger=sp.logger.name):
        assert sp.prepare_placement(duet_wav, one) is None
    assert all(r.levelname == "DEBUG" for r in caplog.records)


def test_prepare_placement_on_a_mono_stem_reads_only_its_header(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mono = _write_wav16(tmp_path / "mono.wav", [0.1] * 800)
    _refuse_full_read(monkeypatch)
    assert sp.prepare_placement(mono, DUET_ALIGNMENT) is None


@pytest.mark.parametrize("data", [b"fLaC\x00\x00\x00\x22", b"RIFF\x04\x00\x00\x00WAVE"])
def test_prepare_placement_on_an_unreadable_stem_does_not_raise(
    tmp_path: Path, data: bytes, caplog: pytest.LogCaptureFixture
) -> None:
    path = _write_raw_bytes(tmp_path / "stem.wav", data)
    with caplog.at_level("DEBUG", logger=sp.logger.name):
        assert sp.prepare_placement(path, DUET_ALIGNMENT) is None
    assert all(r.levelno < 30 for r in caplog.records)


def test_prepare_placement_survives_an_unexpected_failure(
    duet_wav: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A reporting step must not turn a good prepare into a failed one."""

    def broken(*args, **kwargs):
        raise ValueError("something nobody anticipated")

    monkeypatch.setattr(sp, "report_from_alignment", broken)
    with caplog.at_level("WARNING", logger=sp.logger.name):
        assert sp.prepare_placement(duet_wav, DUET_ALIGNMENT) is None
    assert "unaffected" in caplog.text


def test_placement_summary_is_plain_json_with_off_side_spans(tmp_path: Path) -> None:
    path = _drifting_wav(tmp_path)
    alignment = AlignmentResult(
        segments=tuple(
            _seg(i, s.start, s.end, name)
            for i, (name, s) in enumerate(
                sorted(
                    ((n, s) for n, spans in DRIFT_SPANS.items() for s in spans),
                    key=lambda item: item[1].start,
                )
            )
        ),
        track_duration=8.0,
    )
    report = sp.prepare_placement(path, alignment)
    assert report is not None and not report.separated
    summary = sp.placement_summary(report)
    assert json.loads(json.dumps(summary)) == summary
    assert summary["separated"] is False
    assert summary["source"] == str(path)
    assert {row["singer"] for row in summary["singers"]} == {"A", "B"}
    assert {"side", "balance_db", "correlation", "consistency", "seconds"} <= set(
        summary["singers"][0]
    )
    assert summary["off_side"] and {row["singer"] for row in summary["off_side"]} == {"B"}
    assert summary["reasons"] == list(report.reasons)
    # The same spans format_report lists: one rule, two renderings.
    text = sp.format_report(report)
    for row in summary["off_side"]:
        assert f"[{row['start']:g}-{row['end']:g}]" in text


def test_summary_lines_name_verdict_sides_and_off_side_spans(tmp_path: Path) -> None:
    path = _drifting_wav(tmp_path)
    report = sp.placement_report(path, DRIFT_SPANS)
    lines = sp.summary_lines(report)
    assert 1 <= len(lines) <= 4
    assert "NOT SEPARATED" in lines[0]
    assert "A left" in lines[0] and "dB" in lines[0]
    assert any("off their singer's side" in line for line in lines)
    assert any("B [" in line for line in lines)
    sep = sp.summary_lines(sp.placement_report(_drifting_wav(tmp_path), DRIFT_SPANS,
                                               within=sp.Span(0, 6.0)))
    assert "SEPARATED" in sep[0] and "NOT" not in sep[0]
    assert not any("off their singer's side" in line for line in sep)


def test_summary_lines_cap_a_long_off_side_list() -> None:
    m = sp.Measure(1.0, -10.0, -2.0, 0.8, False)
    good = sp.Measure(1.0, -2.0, -10.0, 0.8, False)
    spans = tuple((sp.Span(float(i), i + 1.0), m) for i in range(12)) + tuple(
        (sp.Span(100.0 + i, 101.0 + i), good) for i in range(40)
    )
    pooled = sp.Measure(52.0, -3.0, -9.0, 0.8, False)
    singer = sp.SingerPlacement("B", pooled, spans, "left", 40 / 52)
    report = sp.PlacementReport(
        Path("x.wav"), 8000, 2, 200.0, (singer,), None, (), False, ("r",), {}
    )
    text = "\n".join(sp.summary_lines(report))
    assert "and 6 more" in text
    assert len(sp.placement_summary(report)["off_side"]) == 12


def test_the_prepare_path_pulls_in_nothing_heavy(duet_wav: Path) -> None:
    """The prepare path runs on every --prepare with a stereo stem: it must
    stay stdlib-only, unlike split (numpy) and identity (pyannote/torch)."""
    import subprocess

    # Compared against what was loaded at startup: an env with the [diarize]
    # extra preloads the bare ``pyannote`` namespace from a .pth file.
    code = (
        "import sys, json\n"
        "before = set(sys.modules)\n"
        "import music_video_maker.cli\n"
        "from music_video_maker import stereo_placement as sp\n"
        "from music_video_maker.contracts import AlignedSegment, AlignmentResult\n"
        "segs = tuple(AlignedSegment(index=i, text='la', start=s, end=e, characters=(c,))\n"
        "             for i, (s, e, c) in enumerate([(0, 1, 'A'), (1, 2, 'B'), (2, 3, 'A')]))\n"
        f"r = sp.prepare_placement({str(duet_wav)!r}, AlignmentResult(segments=segs, "
        "track_duration=6.0))\n"
        "assert r is not None\n"
        "json.dumps(sp.placement_summary(r)); sp.summary_lines(r)\n"
        "heavy = ('numpy', 'torch', 'pyannote', 'pyannote.audio', 'scipy')\n"
        "print([m for m in heavy if m in sys.modules and m not in before])\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
