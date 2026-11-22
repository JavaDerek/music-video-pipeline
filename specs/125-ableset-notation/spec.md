# Feature Specification: Understand AbleSet's Locator notation

**Feature directory**: `specs/125-ableset-notation`
**Repository**: music-video-pipeline (public, MIT)
**Issue**: #125
**Created**: 2026-11-21
**Status**: Revised after red-team review, 2026-11-21. Stories 1 to 3 are released for the unattended build. Story 4 stays held.
**Input**: "The band's set is driven by AbleSet, which already defines how Locator names mark songs, sections, tags and flags. Read that notation. Withdraw the invented `Sing:` prefix. Use the standard that exists."

This repository's own `CLAUDE.md` governs the work and wins over the shared constitution where they differ. Public repository: nothing from any private repository appears here.

## Why this exists

`ableton.py` returns each Locator's name unchanged. On a set prepared for AbleSet those names carry notation: a prefix that says "this is a section", tags, descriptions, flags that control playback, and Locators that are instructions and not places in a song. Passed through raw, they would give concert mode sections called `> Verse 2 #rock +LOOP` and treat `STOP` as a part of the song.

Separately, a convention was decided on 2026-11-21 to mark sung sections with a `Sing:` prefix. In AbleSet a Locator with no prefix is a song, so `Sing: Verse 1` would appear in the band's setlist as a new song. The convention is withdrawn by this feature. The rule being applied: use the standard that exists, and invent only when there is none.

## What the standard provides

From AbleSet's released Locator Notation documentation (see `research.md`, rows A1 to A15). This table is a summary and is known to be incomplete; the full grammar must be established from the released documentation first (FR-001). Do not work from the beta documentation.

| Written in the Locator name | Meaning |
|---|---|
| `Song Title` | Start of a song |
| `> Verse 2`, `>> Chorus` | Section; quick-jump section |
| `{Tuning: C, Capo 1}` | Description |
| `#rock` | Tag |
| `[3:20]`, `[blue]` | Duration; colour |
| `+LOOP`, `+LOOP:4`, `+PAUSE`, `+SKIP` | Flags |
| `STOP`, `SONG END` | Stop and jump behaviour. These are instructions, not places in a song |
| leading `.` on a song's own Locator | Still a song. Playback stops at that boundary, before the song starts (A7a) |
| `AUTOSTOP`, `[nosong]`, `>>>` transitions, `+END` | In the released notation (A14). Meaning to be recorded from the documentation |
| leading `*` | Ignored by AbleSet |

## User Scenarios & Testing

### User Story 1: Parse a Locator name into its parts (Priority: P1)

A caller hands the parser one Locator name and gets back what kind of Locator it is, its clean display name, and its description, tags, duration, colour and flags.

**Why this priority**: everything else in this feature, and three tools outside this repository, depend on this one function.

**Independent Test**: a table of example names taken from AbleSet's documentation, each with its expected parts.

**Acceptance Scenarios**:

1. **Given** a plain name, **When** parsed, **Then** the result is a song with that name.
2. **Given** a name starting with `>` or `>>`, **When** parsed, **Then** the result is a section or a quick-jump section, with the prefix and surrounding spaces removed from the name.
3. **Given** a name carrying a description, tags, a duration, a colour and flags in any documented order, **When** parsed, **Then** each is returned in its own field and the clean name contains none of them.
4. **Given** `STOP`, `SONG END` or a name with a leading `*`, **When** parsed, **Then** the result's kind says what it is, and it is not a song or a section.
4a. **Given** a song name with a leading dot, **When** parsed, **Then** the result is a song, its clean name has no dot, and its stop-before flag is set. An earlier draft of this spec classed it as "not a song", which would have dropped that song from the set.
4b. **Given** each of `AUTOSTOP`, `[nosong]`, a `>>>` transition and `+END`, **When** parsed, **Then** the result is what the released documentation says it is. Each has its own fixtures taken from the documentation's examples.
5. **Given** a name with something the grammar does not cover, **When** parsed, **Then** the unrecognised text stays in the clean name, a warning is recorded on the result, and nothing is raised. A band's setlist must not be unreadable because of one odd Locator.
6. **Given** any name, **When** parsed, **Then** the original text is kept on the result unchanged.

### User Story 2: Turn a set's Locators into songs and sections (Priority: P1)

A caller reads a set and gets its songs in order, each with its sections and their start and end times, with control Locators applied and not listed as content.

**Why this priority**: this is the shape concert mode and a live show tool need.

**Independent Test**: a synthetic set with three songs, one of them dotted, sections, a `STOP`, an ignored Locator and a `SONG END`; the expected structure is written out by hand in the test.

**Acceptance Scenarios**:

1. **Given** Locators for several songs, **When** structured, **Then** each song runs from its Locator to the next song Locator, `SONG END`, or the end of the set.
2. **Given** section Locators inside a song, **When** structured, **Then** each section runs to the next Locator of any content kind.
3. **Given** a `SONG END` before the next song, **When** structured, **Then** the song ends there and the gap after it belongs to no song.
4. **Given** an ignored Locator, **When** structured, **Then** it affects nothing and is listed separately as ignored.
5. **Given** a section Locator before any song Locator, **When** structured, **Then** it is reported as an orphan with a warning, not attached to a guessed song.
5a. **Given** a dotted song Locator, **When** structured, **Then** the set has that song, starting at that Locator, with its stop-before flag set. The count of songs equals the count AbleSet would show.
5b. **Given** Locators that control playback (stops, loops, skips, transitions, end markers), **When** structured, **Then** the arrangement spans, meaning where each song and section sits on the timeline, are the same as if those controls were absent, except where the documentation says a control ends a song. Playback behaviour is carried as flags on the song or section and in a separate list of control points. A caller that only wants "what is at beat N" never has to interpret a playback flag.
6. **Given** the existing generic marker contract, **When** this feature lands, **Then** `markers.py` is unchanged and still knows nothing about AbleSet. The AbleSet layer produces markers; it does not alter what a marker is.

### User Story 3: Read tags, and withdraw the invented prefix (Priority: P1)

A caller can ask which sections carry a given tag. The `Sing:` prefix is not recognised anywhere.

**Why this priority**: tags are AbleSet's own extension point, and reading them generically is what makes an invented prefix unnecessary.

**Independent Test**: a synthetic set where two sections carry a tag; a query for that tag returns exactly their spans.

**Acceptance Scenarios**:

1. **Given** sections with tags, **When** a caller asks for spans carrying a tag, **Then** it gets the start and end of each matching section, matched without regard to letter case.
2. **Given** a Locator named `Sing: Verse 1`, **When** parsed, **Then** it is a song called `Sing: Verse 1`, exactly as AbleSet would treat it, and a warning notes that it looks like the withdrawn convention.
3. **Given** the repository, **When** searched, **Then** no code, test or document presents `Sing:` as a supported convention.

[NEEDS CLARIFICATION: how sung sections will be marked. The two candidates both use what AbleSet already defines: a tag on the section (for example `#sing`), or the set's lyrics track if it has one. The repository owner decides after seeing how the real set is marked today. This story delivers the generic tag query; it does not hard-code a tag name for "sung".]

### User Story 4: Read sections and lyric lines from tracks (Priority: P3)

Where a set defines sections with clips on a Sections track, or lyric lines with clips on a lyrics track, a caller can read those too.

**Why this priority**: AbleSet supports both, and a lyrics track would mark sung passages line by line with no extra work. It is P3 because it needs clip reading, which the Locator reader does not do, and because whether the band's set uses either is not yet known.

**Independent Test**: a synthetic set with a Sections track and a lyrics track; expected sections and lines written out in the test.

**Acceptance Scenarios**:

1. **Given** a track named "Sections" or flagged `+SECTIONS`, **When** read, **Then** each clip's start becomes a section start, alongside any Locator-defined sections, with a rule for duplicates taken from AbleSet's documentation.
2. **Given** a track flagged `+LYRICS`, **When** read, **Then** each clip becomes a lyric line with start, end and text, with bracketed display attributes removed from the text and kept separately.
3. **Given** a set with neither, **When** read, **Then** the result says so and nothing fails.

[NEEDS CLARIFICATION: do not start this story until the real set has been looked at. If it uses neither track, this story stays unbuilt.]

### Edge Cases

- A song title that legitimately contains `#`, `+`, `{`, `[`, `>` or a leading dot. Establish from the documentation how AbleSet treats each, and follow it. Where the documentation is silent, keep the text in the name and warn.
- Unbalanced brackets or braces.
- A flag with an unknown name: kept as a flag with its text, with a warning.
- Two tags that differ only by case: treated as the same tag.
- An empty name after notation is removed: the kind is kept, the name is empty, and a warning is recorded.
- Square brackets holding something that is neither a duration nor a known colour. An older AbleSet manual says ClyphX cues in brackets are ignored (A12): classify as "other bracketed text" and keep it.
- Non-Latin text and emoji in names: preserved exactly.

## Requirements

### Functional Requirements

- **FR-001**: The first task MUST be to read AbleSet's released Locator Notation documentation in full and record the grammar as a table of examples in this feature's `research.md`. That table is the fixture set. It MUST include examples for the leading dot, `AUTOSTOP`, `[nosong]`, `>>>` transitions and `+END`.
- **FR-002**: The parser MUST classify each Locator name by kind: song, section, quick-jump section, and whichever instruction and transition kinds the released documentation defines, plus ignored and unrecognised. A leading dot is not a kind. It is a stop-before flag on a song.
- **FR-003**: The parser MUST return the clean name, description, tags, duration, colour, flags and stop-before as separate fields, and MUST keep the original text.
- **FR-003a**: The structuring function MUST keep arrangement spans separate from playback behaviour, as in Story 2, scenario 5b.
- **FR-004**: The parser MUST NOT raise on any input string. Problems become warnings on the result.
- **FR-005**: A structuring function MUST turn a set's Locators into ordered songs with sections and spans, applying control Locators as in Story 2.
- **FR-006**: A query MUST return the spans of sections carrying a given tag.
- **FR-007**: The generic marker contract in `markers.py` MUST NOT change. The AbleSet layer is a producer of markers, as the Live set reader is.
- **FR-008**: The existing reader's default behaviour MUST NOT change: a caller that does not ask for AbleSet parsing gets names verbatim, as today.
- **FR-009**: No code or document may present a `Sing:` prefix as supported. Existing mentions are removed or marked withdrawn, with a pointer to this issue.
- **FR-010**: The parser MUST be usable with no Live set at all, on plain strings, because run-time tools receive Locator names over the network.
- **FR-011**: Tests MUST be written first, from the documentation's own examples.
- **FR-012**: The feature's documentation MUST state which version of AbleSet's documentation the grammar was taken from, the date, and that it is unverified against a real set until one has been read.
- **FR-013**: There MUST be one implementation of this parser, in this repository. Other tools import it. The documentation MUST also say that a tool reading names from a running AbleSet should show the display names AbleSet reports and not re-parse them.

### Key Entities

- **Parsed Locator**: kind, clean name, original text, description, tags, duration, colour, flags, stop-before, warnings.
- **Song**: name, start, end, sections, stop-before, and the parsed Locator it came from.
- **Control point**: a position and a playback instruction, kept apart from songs and sections.
- **Section**: name, start, end, quick-jump or not, tags, flags.
- **Lyric line** (Story 4): start, end, text, display attributes.

## Success Criteria

- **SC-001**: Every example in the documentation-derived table parses to its expected parts.
- **SC-002**: No string, including random ones in a property-based test, makes the parser raise.
- **SC-003**: The existing test suite passes unchanged, and callers that do not opt in see no difference.
- **SC-004**: The synthetic three-song set structures to exactly the expected songs, sections and spans, and the dotted song is one of the three.
- **SC-005**: When the band's real set is first read, every Locator is classified, the count of warnings is reported on the issue, and each warning becomes a grammar fix or a recorded limitation.

## Assumptions

- AbleSet's notation is as `research.md` reports. Reported, not Confirmed; the page was only partly read.
- The grammar is taken from the released documentation. Which version a given band has installed is theirs to check.
- Other tools will depend on this parser. Its public interface should be small and stable.
