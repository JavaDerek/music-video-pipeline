# Feature Specification: Read Live sets that change tempo

**Feature directory**: `specs/124-tempo-map`
**Repository**: music-video-pipeline (public, MIT)
**Issue**: #124
**Created**: 2026-11-21
**Status**: Revised after red-team review, 2026-11-21. Held: not in the first unattended release. Story 0 is the first thing to build when it is released.
**Input**: "`ableton.py` refuses any set with tempo automation. A progressive rock set changes tempo. Make the reader convert Locator positions correctly through tempo changes, and keep refusing whatever it still cannot convert exactly."

This repository's own `CLAUDE.md` governs the work and wins over the shared constitution where they differ. Public repository: nothing from any private repository appears here.

## Why this exists

A Locator's position in a Live set is stored in beats. A video timeline is in seconds. With one tempo the conversion is a multiplication; with tempo changes it depends on every change before the Locator. Today the reader refuses such sets outright, which was the right call when it was written and is now a blocker: the band's show set is expected to change tempo, and two consumers need its Locators in seconds (concert mode, issue #22, and a live show tool).

The danger this feature must not introduce is the one the refusal was guarding against: a Locator placed slightly wrong, silently, and progressively more wrong through the set.

## The refusal has gaps today

Read from `ableton.py` on 2026-11-21 (`research.md`, M4a and M4b):

1. `read_tempo_bpm` takes the first `<Tempo>` element it finds and counts tempo events under that element only. If Live writes the tempo envelope somewhere else, a set with tempo changes is read as constant tempo and nothing is refused.
2. `read_ableton_locators` catches every error from the tempo read, including the automation refusal, and carries on when the caller passed `tempo_bpm`. A caller can therefore get wrong times from a set the reader itself would have refused.

Both are fixed before any conversion is added (Story 0).

## User Scenarios & Testing

### User Story 0: Close the refusal gaps (Priority: P1, first)

A set with tempo changes is refused every time, wherever the changes are written in the file, and whatever the caller passes.

**Why this priority**: it is a fault in released code, and every later story depends on finding the tempo data reliably.

**Independent Test**: set files with tempo changes, generated independently of the reader (see FR-009), one for each place the installed Live versions write the envelope. Each is refused. Then the same files with `tempo_bpm` passed: each is still refused.

**Acceptance Scenarios**:

1. **Given** a set whose tempo changes, **When** the reader runs, **Then** it finds the changes wherever that Live version writes them, and refuses until Story 1 or 2 supports them.
2. **Given** a set the reader refuses because of tempo changes, **When** the caller passes `tempo_bpm`, **Then** the reader still refuses. The message says an override cannot be applied to a set that changes tempo.
3. **Given** a set with a constant tempo that the reader can read, **When** the caller passes a different `tempo_bpm`, **Then** the override applies and is logged, as today.
4. **Given** a set where the tempo cannot be found at all, **When** the caller passes `tempo_bpm`, **Then** the override applies only if the reader has positively established that there are no tempo changes. If it cannot establish that, it refuses.
5. **Given** tempo data in a layout the reader does not recognise, **When** it runs, **Then** it refuses and names what it found. "Not found where expected" is never read as "constant".

[NEEDS CLARIFICATION: where Live writes the tempo envelope (M4b). The target is the latest released Ableton Live. Establish the layout from set files saved by that version before writing the search, and refuse files from versions whose layout has not been established. Do not infer it from the existing reader's comments.]

### User Story 1: Convert Locators through stepped tempo changes (Priority: P1)

A set changes tempo instantly at certain points. The reader returns every Locator at the correct time in seconds.

**Why this priority**: instant changes at song or section boundaries are the commonest case in a multi-song set, and the arithmetic is exact.

**Independent Test**: a synthetic set with known tempo steps and Locators either side of each; expected times computed by hand in the test.

**Acceptance Scenarios**:

1. **Given** a set with one tempo step, **When** the reader runs, **Then** Locators before the step are placed by the first tempo and Locators after it by both tempos in sequence.
2. **Given** a Locator exactly on a tempo step, **When** the reader runs, **Then** its time is the time of the step.
3. **Given** several steps, **When** the reader runs, **Then** every Locator's time equals the sum of each segment's beats divided by that segment's tempo.
4. **Given** a set with no tempo automation, **When** the reader runs, **Then** results are identical to today's, to the last digit.

### User Story 2: Convert Locators through tempo ramps (Priority: P2)

A set changes tempo gradually between two points. The reader returns correct times through and after the ramp.

**Why this priority**: the conversion is an integral, so there is more to get wrong, and it follows Story 1 so that stepped sets are unblocked first. It is not optional: the show set this feature was requested for is reported to use gradual tempo changes, so that set stays refused until this story is done.

**Independent Test**: a synthetic set with one linear ramp of known shape; expected times from the closed-form integral, computed independently in the test.

**Acceptance Scenarios**:

1. **Given** a linear ramp between two tempos, **When** the reader runs, **Then** a Locator inside the ramp and a Locator after it are placed to within a stated tolerance of the exact value.
2. **Given** a ramp whose shape the reader does not support, **When** the reader runs, **Then** it refuses, naming the position and the shape it found.

[NEEDS CLARIFICATION: how Live stores a ramp in the set file, and whether a ramp is linear in tempo against beats. Both must be established from Live's documentation or a real file before Story 2 is built. Until then ramps keep being refused.]

### User Story 3: Keep refusing what cannot be converted exactly (Priority: P1)

Where the reader cannot be sure, it says so and returns nothing.

**Why this priority**: a wrong time that looks right is worse than no time. This is the property the existing refusal protects.

**Independent Test**: fixtures for each unsupported case; each produces a refusal that names what was found.

**Acceptance Scenarios**:

1. **Given** tempo data the reader does not recognise, **When** it runs, **Then** it raises the existing error type with a message naming what was found and where.
2. **Given** any refusal, **When** the caller inspects the result, **Then** no partial list of markers has been returned.
3. **Given** a successful read through tempo changes, **When** the reader logs, **Then** it reports how many tempo changes were applied, so a reader of the log can sanity-check the result.

### User Story 4: Offer positions in beats as well as seconds (Priority: P2)

A caller that needs the original beat positions can get them alongside the seconds.

**Why this priority**: tools that talk to Live at run time work in beats. AbletonOSC reports cue point times in beats, and the Live Object Model documents them so (`research.md` L13). A beat-based consumer needs no seconds at all, so this story does not depend on Stories 1 and 2 and may be built straight after Story 0.

**Independent Test**: read the synthetic set and confirm beats match the file and seconds match the conversion.

**Acceptance Scenarios**:

1. **Given** a set, **When** a caller asks for Locators with beats, **Then** each comes with its beat position, its time in seconds and its name.
2. **Given** existing callers of the current functions, **When** this feature lands, **Then** they see no change in return types, and no change in behaviour except the refusals added by Story 0.
3. **Given** a set with tempo changes that Stories 1 and 2 do not yet support, **When** a caller asks for beats only, **Then** it gets beat positions and names, with seconds absent and marked as not converted. Seconds are never filled in by guesswork.

### Edge Cases

- A tempo change before the first Locator.
- Two tempo events at the same position.
- A tempo event after the last Locator (ignored for conversion, counted in the log).
- Tempo of zero or a negative or non-numeric value: refuse.
- A very long set: accumulated rounding must stay below the stated tolerance at the last Locator.

## Requirements

### Functional Requirements

- **FR-001**: The reader MUST convert beat positions to seconds through the set's tempo changes for instant steps.
- **FR-002**: The reader MUST convert through linear ramps once their storage and shape are established (Story 2), and MUST refuse them until then.
- **FR-003**: The reader MUST refuse any tempo data it cannot convert exactly, with a message naming what and where, and MUST return no markers in that case.
- **FR-004**: Results for sets with constant tempo MUST be unchanged.
- **FR-005**: The reader MUST offer beat positions alongside seconds through a new, additive interface. Existing functions keep their signatures and results.
- **FR-006**: The conversion MUST be a pure function of the tempo data and a beat position, tested on its own, apart from file reading.
- **FR-007**: The module's documentation MUST continue to state plainly that it is unverified against a real set file until one has been tested, and MUST record the outcome when one is.
- **FR-008**: Tests MUST be written first and MUST compute expected values independently of the code under test.
- **FR-009**: Before the reader claims support for tempo steps, the place each installed Live version writes the tempo envelope MUST be verified with set files that were not produced by this repository's own fixture code: files saved by Live itself, sanitised, or generated by an independent tool. The finding goes in `research.md`.
- **FR-010**: The reader MUST have a written refusal contract, in the module's documentation and tested line by line: every condition under which it refuses; the conditions under which `tempo_bpm` may override the file; and the statement that an override never applies to a set that changes tempo or whose tempo data could not be fully read.
- **FR-011**: The new map-reading interface MUST follow the same contract and MUST NOT accept an override that bypasses a refusal.
- **FR-012**: The reader MUST look for tempo events in every place FR-009 identifies, and MUST refuse when it finds tempo data in a layout it does not recognise.

### Key Entities

- **Tempo event**: a position in beats and a tempo, with a marker of whether the change to it is instant or gradual.
- **Tempo map**: the ordered tempo events of a set.
- **Locator**: a name with a position in beats and, after conversion, in seconds.

## Success Criteria

- **SC-001**: For every synthetic fixture, each Locator's time matches the hand-computed value within the stated tolerance.
- **SC-002**: The existing test suite passes unchanged, except any test that relies on `tempo_bpm` getting past a refusal. Those are rewritten to expect the refusal and are listed on the issue.
- **SC-003**: Every unsupported input produces a refusal, never a time, with and without `tempo_bpm`.
- **SC-004**: When a real set file is first read, the result is checked against positions read from Live itself, and the finding is written into the module's documentation and the issue.

## Assumptions

- The layout of tempo data in a set file is not yet established (M4b). The existing reader's comments are not evidence.
- A copy of the band's real set will be available after the first rehearsal. It stays private and never becomes a fixture here.
