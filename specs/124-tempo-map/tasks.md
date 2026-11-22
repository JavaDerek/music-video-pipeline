# Tasks: #124 offline verification and refusal repair

Spec Kit 1.4.3 tasks workflow, generated setup-tasks template inspected. Tests
precede code; no extension hooks installed. Whole-feature completion is blocked.

## Phase 1: setup and verification

- [x] T001 Preserve supplied specs/124-tempo-map/spec.md; record input provenance in plan-input.md.
- [x] T002 Read primary sources, dispatch independent research and record exact target/evidence gaps in verification.md and research.md.
- [x] T003 Run clarify/plan, document T124-1/T124-2 in QUESTIONS.md, gate dependent schema/conversion work in plan.md.

## Phase 2: independent Story 0 / Story 3 repair

Independent test: a BPM override never rescues a known refusal; invalid numbers
produce AbletonError with no partial results, on self-authored legacy fixtures.

- [x] T004 [US0] Write failing override-bypass and unreadable-tempo tests in tests/test_ableton.py; replace the test that relied on the unsafe missing-tempo fallback.
- [x] T005 [US0] Remove tempo-read error recovery in music_video_maker/ableton.py per contracts.md and data-model.md tempo_bpm; retain valid override logging/signatures.
- [x] T006 [US3] Write failing invalid-number/overflow tests in tests/test_ableton.py, then reject invalid BPM/beat/seconds in music_video_maker/ableton.py per data-model.md.

## Phase 3: blocked evidence-dependent work

- [ ] T007 [US0] Obtain independent current-release synthetic saved-set/reference probes and verify every tempo source before changing the XML search in music_video_maker/ableton.py. BLOCKED T124-1 / FR-009.
- [ ] T008 [US1] Specify and test pure step conversion and connect the verified reader after T007, using independently computed expectations in tests/test_ableton.py. BLOCKED Story 0.
- [ ] T009 [US2] Verify saved curve interpolation/encoding before ramp conversion in music_video_maker/ableton.py. BLOCKED T124-2.
- [ ] T010 [US4] Design additive beat/seconds API without changing existing signatures, after full Story 0 in music_video_maker/ableton.py. BLOCKED T007.

## Phase 4: bounded repair validation

- [x] T011 Run targeted/full offline suites and ruff; record actual results and remaining high finding in specs/124-tempo-map/status.md.

Dependencies: T001–T003 before repairs; T004→T005 and test-first T006 are
independent of T007. T007 gates T008–T010. T011 validates only completed repairs.
Parallel opportunities: primary-source research and independent fixture/source
review; code edits to ableton.py remain sequential. No deployment or device work.
