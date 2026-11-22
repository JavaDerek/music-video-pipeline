# Tasks: AbleSet notation, Stories 1–3

Input: spec.md, plan.md, research.md, data-model.md, contracts/python-api.md.
No extension hooks installed. Test-first execution; no commits or publication.

## Phase 1: setup

- [x] T001 Pin Spec Kit 1.4.3, trial Codex integration in scratch, install .specify/ and .agents/skills/ without changing git branches.
- [x] T002 Preserve supplied specs/125-ableset-notation/spec.md and record planning-input provenance in plan-input.md.

## Phase 2: verification before implementation

- [x] T003 Read primary sources and record exact versions and grammar examples in specs/125-ableset-notation/research.md.
- [x] T004 Run clarify/plan workflows and record unresolved requirements in QUESTIONS.md and feature clarification.md.

## Phase 3: Story 1 — pure parser (P1)

Independent test: documentation examples and arbitrary strings, without I/O.

- [x] T005 [US1] Write independently expected fixtures in tests/fixtures/ableset/notation.json and failing parser tests in tests/test_ableset.py.
- [x] T006 [US1] Implement music_video_maker/ableset.py parser and ParsedLocator per data-model.md ParsedLocator.original, ParsedLocator.kind and ParsedLocator.duration_seconds; preserve unsupported text and warnings.
- [x] T007 [US1] Add Hypothesis to pyproject.toml dev extras and property tests in tests/test_ableset.py; verify arbitrary strings never raise, including large numeric annotations.

## Phase 4: Story 2 — arrangement structure (P1)

Independent test: explicit three-song timeline, including dotted song and gaps.

- [x] T008 [US2] Write failing arrangement tests with hand-authored expectations in tests/test_ableset.py, including stop boundaries and playback-invariant spans.
- [x] T009 [US2] Implement structure_locators and to_marker_track in music_video_maker/ableset.py per data-model.md PositionedLocator.time, Section.start/end, Song.start/end and Song.non_song; leave markers.py and ableton.py unchanged.

## Phase 5: Story 3 — tags and withdrawn prefix (P1)

Independent test: exactly two matching section spans, case-insensitive.

- [x] T010 [US3] Write failing tag-query and withdrawn-prefix tests in tests/test_ableset.py; search repository for supported-prefix claims.
- [x] T011 [US3] Implement tagged_spans and withdrawn-prefix warning in music_video_maker/ableset.py; no fixed sung tag.

## Phase 6: validation and documentation

- [x] T012 Document version, unverified real-set compatibility and public API in docs/ableset-notation.md; link from README.md.
- [x] T013 Run targeted and existing offline suites, ruff, privacy and scope checks; record results in specs/125-ableset-notation/status.md.

## Dependencies and execution

T001–T004 precede implementation. T005→T006; T007 validates parser independently.
T008→T009 uses parsed locators. T010→T011 uses structured sections. T012–T013
finish the release. All test tasks run red before implementing their feature.
MVP is Story 1, then add Stories 2–3. No feature source tasks run in parallel
because they share ableset.py. Independent documentation/source review can run
alongside fixture authoring; no additional implementation agents are required.


## Follow-up review

- [x] T014 [US1] Reproduce description/transition and malformed-scope text-loss failures in tests/test_ableset.py, then repair scope handling in music_video_maker/ableset.py.
- [x] T015 Record reviewed behavior and full-suite validation in specs/125-ableset-notation/review.md; keep supplied spec unchanged.
