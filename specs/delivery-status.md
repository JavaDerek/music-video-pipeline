# Source delivery verification — 2026-11-22

Applied the pending #125 parser and partial #124 refusal repairs to current
upstream main at f39d9df. Preserved all supplied feature files and functional
edits; no superseded local history was merged into the upstream history. Existing
upstream privacy corrections and newer features remain intact.

Verified on Linux / Python 3.12.13, with dev and stereo extras:

- Full offline suite: **4,315 passed, 16 skipped, 11 integration tests deselected**;
  **95.11%** branch-inclusive coverage. Integration/GPU/live-server tests were
  excluded, matching the CI command.
- Full `ruff check .` passed. The pinned Spec Kit command helper's intentional
  stderr diagnostic has a narrow T201 exemption; its vendor source is unchanged.
- Privacy checks of all pending files/added lines found no private project/rig
  references, workspace paths, unexpected binaries or credential patterns.
- README now distinguishes unchanged default Locator names from the separate
  intentional tightening of BPM-override refusal behavior.

Built scope remains #125 Stories 1–3 and the documented partial #124 Story 0
repair. **T124-1 / FR-009** still blocks complete current-version tempo-source
detection; **T124-2** still blocks saved-curve/duplicate-event semantics. No
tempo-map conversion, new beats API or held track/lyrics reader is claimed.

No actual set, device, GPU, model service or package publication was used for this
delivery. Work is committed directly on main; no branch or pull request is used.
Earlier feature status notes describe their original validation base and
pre-commit state; this note records validation on the newer upstream codebase.
