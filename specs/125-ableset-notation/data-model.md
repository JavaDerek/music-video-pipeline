# Data model

- ParsedLocator: original text, kind, clean name, optional description,
  case-insensitively deduplicated tags (first spelling kept), optional
  duration_seconds and colour, flags, stop_before, transition target, CSS classes,
  other bracket contents, warnings. `ParsedLocator.original` is unchanged;
  unknown fragments stay visible. `ParsedLocator.kind` is song, non_song,
  section, quick_jump_section, stop, autostop, song_end, ignored or unrecognised.
  `ParsedLocator.duration_seconds` is nonnegative metadata, not an arrangement end.
- PositionedLocator: finite nonnegative time (seconds here; any one consistent
  unit is accepted, such as beats), parsed Locator.
- Section: start/end in the caller's arrangement unit and parsed Locator. Quick-jump,
  tags and flags are exposed from the Locator.
- Song: name, start/end, parsed Locator and sections. `Song.non_song` distinguishes
  unnumbered setlist entries. Stop-before is exposed from the Locator.
- ControlPoint: time, instruction, parsed Locator. Carries playback behavior only.
- StructuredSet: ordered entries, filtered songs/non_songs views, control points,
  ignored points, orphan sections, unrecognised points, warnings. No inferred
  content is created for orphans or ambiguous locator kinds.

`PositionedLocator.time` and the caller's end_time must be finite and nonnegative;
input times must be unique and within end_time. Unordered input is sorted.
`Section.start/end` and `Song.start/end` come only from authored content/end
boundaries. Last sections end with their containing entry. Ignored locators
have no effect. Empty structured input is valid. Structuring rejects invalid
times; the plain-string parser never raises on a string.
