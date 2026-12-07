# Python API contract

`music_video_maker.ableset` exposes:

- `parse_locator(text: str) -> ParsedLocator`: no I/O, preserves original,
  returns warnings for unknown or ambiguous notation.
- `structure_locators(locators: MarkerTrack | Iterable[Marker], *, end_time: float)
  -> StructuredSet`: times in any one consistent unit (seconds in this
  repository; beats for a show stand-in), kept unchanged in the result; only
  order and equality are used. end_time is supplied by the caller.
- `tagged_spans(structured: StructuredSet, tag: str) -> tuple[tuple[float, float], ...]`:
  all explicitly tagged section spans in arrangement order, case-insensitive.
- `to_marker_track(structured: StructuredSet) -> MarkerTrack`: clean content
  names at authored times; excludes controls, ignored and orphan points.

The existing `read_ableton_locators` is unchanged. Compose it explicitly with
`structure_locators`. Its constant-tempo limitations still apply. Running AbleSet
display names are already cleaned: show them directly, without reparsing.

Notation is grounded in release 3.1.9 documentation, not tested against Live or
AbleSet. ClyphX ambiguity is Q125-1, not silently counted as supported.
