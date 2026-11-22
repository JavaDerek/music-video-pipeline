# Implementation Plan: AbleSet notation, Stories 1–3

**Git branch**: main | **Feature**: 125-ableset-notation | **Date**: 2026-11-21
**Spec**: [supplied spec](spec.md), preserved without regeneration.

## Summary

Add one pure library module for released AbleSet notation, arrangement structure,
and tag queries. Keep display/playback metadata apart from arrangement times.
Compose the existing opt-in Locator reader with this API; do not alter its defaults.

## Technical Context

- Language: Python 3.10+; tested using the repository's Python environment on Linux.
- Dependencies: stdlib only at runtime. Existing pytest and ruff; add Hypothesis
  to dev dependencies for the explicitly required arbitrary-string property test.
- Storage/network: none in the parser; caller supplies strings, markers and end time.
- Scope: Stories 1–3 only. Linear parsing, ordered timeline assembly, no playback engine.
- Primary sources: released AbleSet docs, latest listed release 3.1.9, page
  modified 2026-02-08. See research.md and the hand-authored fixture table.
- Unknowns: Q125-1 is answered preserve with a warning; unknown bracketed text remains visible
  and warned per the supplied fallback. No broad ClyphX recognition is inferred.
  Q125-2 is outside this release. Q125-3 adds no missing technical requirement.

## Constitution Check

Pass before and after design: no device access, no write functionality, no live
dependency. Public-safe synthetic fixtures and independent expectations only.
Tests precede implementation. No generic marker or default-reader changes.
The existing CLAUDE.md offline test rules apply. Questions remain explicit.
Do not claim complete source compatibility while Q125-1 is open.

## Phase 0: verification

Read the released notation HTML in full, changelog and +END illustrations.
Independently re-read using a research agent, as required by speckit-plan.
Record documented examples and limits, including missing formal precedence and
escaping rules. Read WING 3.1 before implementation, as required by build input.

## Phase 1: design

Use frozen dataclasses and typed kinds. Preserve originals and unsupported text.
Represent non-song setlist entries alongside songs, excluding them from the
`songs` view. STOP/AUTOSTOP/SONG END terminate entries; a dotted song starts a
new one. All other playback instructions leave arrangement spans intact.
Require an explicit arrangement end; never invent a duration or tempo.

## Project Structure

```text
music_video_maker/ableset.py
tests/test_ableset.py
tests/fixtures/ableset/notation.json
docs/ableset-notation.md
specs/125-ableset-notation/{spec,plan-input,plan,research,data-model,quickstart,tasks}.md
specs/125-ableset-notation/contracts/python-api.md
```

## Complexity Tracking

No constitution deviations. User instructions take precedence over interactive
clarification and spec rewriting. Spec Kit 1.4.3 feature_directory metadata is
used to stay on main; no git extension or auto-commit workflow is installed.
