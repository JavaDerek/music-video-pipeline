"""Lyric subtitles for the finished video (issue #131, opt-in via ``subtitles = true``).

The words sung are known to the run, so the finished video can carry them. This module turns
the run's own alignment -- *after* ``[[alignment_override]]`` is applied, so the corrected
truth, not the aligner's first guess -- into:

* **sidecars** next to the video: ``final_video.srt`` / ``.vtt`` (every line, one cue each,
  labelled with who sings it), one pair per strand (``final_video.spine.srt``,
  ``final_video.counterpoint-1.srt``, ...) and a per-word karaoke pair
  (``final_video.words.srt``); and
* **soft ``mov_text`` stream sources** for the mux pass of
  :func:`music_video_maker.assembly.assemble_final_video`: one per strand (a
  ``[simultaneously]`` block gives the spine plus each counterpoint strand) and the
  per-word track, with ``title`` and ``language`` metadata so a player labels them.

Nothing is burned into pixels (issue #131 item 3 is a separate, unbuilt thing) and the
cue builders are :mod:`music_video_maker.alignment_preview`'s own -- the same lines, labels
and flattening a person already reviews there. No subprocess runs here.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from music_video_maker.alignment_preview import (
    Cue,
    FlatCue,
    build_tracks,
    build_word_cues,
    flatten,
    render_srt,
    render_vtt,
)
from music_video_maker.contracts import AlignmentResult

logger = logging.getLogger(__name__)

TAIL_SECONDS = 60.0
"""A blank cue runs this far past the track's end in every embedded stream. ffmpeg's
``-shortest`` stops the whole output at the shortest stream, and a subtitle stream ends at
its last cue -- without the tail the *video* would be cut at the final lyric line."""

LANGUAGE_CODES = {
    "english": "eng", "spanish": "spa", "french": "fra", "german": "deu", "italian": "ita",
    "portuguese": "por", "russian": "rus", "japanese": "jpn", "korean": "kor",
    "chinese": "zho", "dutch": "nld", "swedish": "swe", "polish": "pol",
}


def language_code(lyric_language: str) -> str:
    """ISO 639-2 for a language name (``"English"`` -> ``eng``); ``und`` when unknown."""
    return LANGUAGE_CODES.get(lyric_language.strip().lower(), "und")


@dataclass(frozen=True)
class SubtitleOutputs:
    """What :func:`write_subtitles` wrote."""

    sidecars: tuple[Path, ...]
    streams: tuple[tuple[Path, str, str], ...]
    """``(srt, title, language)`` in stream order, as ``build_mux_args`` takes them."""


def _embedded_srt(cues: list[Cue], end: float) -> str:
    stretches = flatten(cues)
    last = stretches[-1].end if stretches else 0.0
    stretches.append(FlatCue(last, max(last, end) + TAIL_SECONDS, " "))
    return render_srt(stretches)


def write_subtitles(
    alignment: AlignmentResult,
    out_dir: Path,
    stem: str,
    *,
    language: str = "und",
    work_dir: Path | None = None,
) -> SubtitleOutputs:
    """Write the sidecars into ``out_dir`` (named from ``stem``) and the per-stream SRTs the
    mux embeds into ``work_dir`` (default ``out_dir / "_subtitle_streams"``)."""
    out_dir = Path(out_dir)
    work_dir = Path(work_dir) if work_dir is not None else out_dir / "_subtitle_streams"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    tracks = build_tracks(alignment)
    words = build_word_cues(tracks)
    sidecars: list[Path] = []

    def pair(name: str, cues: list[Cue]) -> None:
        ordered = sorted(cues, key=lambda c: (c.start, c.end))
        for suffix, render in ((".srt", render_srt), (".vtt", render_vtt)):
            path = out_dir / f"{name}{suffix}"
            path.write_text(render(ordered), encoding="utf-8")
            sidecars.append(path)

    pair(stem, [c for t in tracks for c in t.cues])
    for track in tracks:
        pair(f"{stem}.{track.key}", list(track.cues))
    pair(f"{stem}.words", words)

    end = alignment.track_duration
    streams: list[tuple[Path, str, str]] = []
    labelled = [(t.title, list(t.cues)) for t in tracks] + [("Words", words)]
    for number, (title, cues) in enumerate(labelled):
        path = work_dir / f"track{number}.srt"
        path.write_text(_embedded_srt(cues, end), encoding="utf-8")
        streams.append((path, title, language))
    logger.info(
        "Wrote %d subtitle sidecar file(s) to %s and %d soft-subtitle source(s) to %s",
        len(sidecars), out_dir, len(streams), work_dir,
    )
    return SubtitleOutputs(tuple(sidecars), tuple(streams))
