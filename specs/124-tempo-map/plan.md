# Implementation Plan: #124 verification and refusal repair

**Git branch**: main | **Date**: 2026-11-21 | **Spec**: supplied spec.md, unchanged.

## Summary

Execute the newly authorised offline phase with Story 0 first. Close the already
reproduced override bypass and reject invalid timing numbers. Do not introduce a
new XML tempo search, step/ramp conversion or beats API while independent current
file-layout evidence is unavailable.

## Technical Context

Python 3.10+, existing setuptools/pytest/ruff conventions. Runtime dependencies:
stdlib only, no new dependency. Linux offline synthetic tests, no Live or devices.
Target Live 12.4.16 (official release notes, 2026-10-30); see verification.md.
The existing repository fixture is self-authored and does not meet FR-009.

## Constitution Check and Phase 0 outcome

Spec Kit 1.4.3 plan workflow run with an explicit feature directory. Primary vendor
sources were read and independent research dispatched as the skill requires.
Verification found no independently inspectable current saved-set/reference pack.
T124-1/T124-2 remain open. **Gate failure for complete file-layout implementation**:
no new schema search, conversions or inferred ramp semantics may proceed.
Independent repairs rely on the already verified code-level bypass, not guessed
vendor storage. They preserve positive constant-tempo behavior and signatures.
No extension hooks installed, no commits or branch changes.

## Phase 1: bounded design

Existing AbletonError and marker types remain in use. Failures reading tempo are
never caught as permission to apply a caller BPM. Reject nonfinite/nonpositive
BPM, nonfinite/negative beat positions, and arithmetic overflow. A valid override
still applies after a successful existing constant-tempo read and logs normally.
This does not certify that the legacy search detects all real tempo automation.

Source: music_video_maker/ableton.py; tests: tests/test_ableton.py.
Documentation: this feature's data-model.md, contracts.md, verification.md,
quickstart.md, research.md, tasks.md and status.md. No new conversion module.

## Deferred phase

Complete Story 0 only after FR-009 evidence identifies every current tempo source,
including tempo leaders. Then implement Stories 1–4 under the supplied spec.
All saved-ramp and duplicate-event choices await independent evidence. The plan
is complete for the bounded repairs and explicitly blocked for the full feature.
