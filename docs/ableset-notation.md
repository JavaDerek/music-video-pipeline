# AbleSet Locator notation

`music_video_maker.ableset` implements issue #125 Stories 1–3 as an opt-in,
offline library. Source: the [released Locator Notation page](https://ableset.com/docs/locator-notation),
modified 2026-02-08, read 2026-11-21. The [official changelog](https://ableset.com/changelog)
listed AbleSet **3.1.9**. This has not been verified against a real set or running
AbleSet. Synthetic tests prove the implementation matches their expectations.

```python
from music_video_maker.ableset import parse_locator, structure_locators, tagged_spans
from music_video_maker.markers import Marker

locator = parse_locator(">> Chorus #example +LOOP:4")
assert locator.name == "Chorus"
assert locator.flags == ("+LOOP:4",)

arrangement = structure_locators(
    [Marker(0, "Song"), Marker(8, "> Verse #example"), Marker(24, "SONG END")],
    end_time=30,
)
assert tagged_spans(arrangement, "EXAMPLE") == ((8, 24),)
```

`parse_locator` retains the original string and returns a typed kind, clean name,
description, tags, duration_seconds, colour, flags, stop_before, transition target,
CSS classes, other bracket contents and warnings. A leading dot remains a song.
`[nosong]` is an unnumbered setlist entry; it remains in `.entries` and `.non_songs`
while `.songs` contains the numbered songs. Section tags have no reserved meaning.
The withdrawn `Sing:` prefix is an ordinary song name with a warning (issue #125).

`structure_locators` uses seconds, requires a caller-supplied end_time and refuses
invalid or duplicate times. STOP, AUTOSTOP and SONG END terminate song entries.
Ignored points affect nothing; orphan sections and unrecognised points remain
separate with warnings. Playback flags, transitions, +END and displayed duration
overrides are retained as metadata and control points, leaving authored spans intact.
No jumps or other playback actions are executed. A +END flag does not remove
the later arrangement sections.

`to_marker_track` produces clean named content points using the existing generic
marker contract. It refuses empty names. That contract carries no song boundaries
or gaps: use StructuredSet for containment queries or authoritative song spans.
`markers.py` and the existing Ableton reader are unchanged. Explicitly compose
`structure_locators(read_ableton_locators(path), end_time=...)` if needed; the
reader's existing constant-tempo limitations still apply. Tempo automation work
is held under issue #124. No track/clip reading is introduced.

The documentation does not publish complete escaping, duplicate scalar precedence
or ClyphX detection rules. Unknown text remains visible and warns; duplicate
descriptions/colours/durations are retained rather than choosing one. The owner
answered Q125-1 to preserve ambiguous bracketed/ClyphX-like locators with warnings,
which is a deliberate compatibility limit relative to AbleSet's documented
ClyphX ignoring. See QUESTIONS.md and the feature research ledger.

When reading names from a running AbleSet, show its already-cleaned display names
directly. Do not feed those names through the raw-Locator parser again.

The follow-up review added scope-aware annotation handling: transition characters
inside a description remain description text, and malformed bracket/brace scopes
remain whole with a warning. No inner fragment is silently consumed as a tag,
flag, colour or transition.

#124 now includes a partial refusal repair: BPM overrides cannot recover from any
tempo-reading error, and nonfinite BPM/beat/seconds values are refused. Full
current-version tempo-layout detection and tempo-map conversion remain blocked
on independent saved-file evidence. See `specs/124-tempo-map/status.md`.
