# Code review follow-up — 2026-11-21

Scope: fresh review of the raw-string parser and arrangement API against the
supplied spec, approved ClyphX fallback and offline constraints. This is agent
review plus independent source research, not an external audit or real-set test.

| Finding | Severity | Location | Resolution |
| --- | --- | --- | --- |
| Global transition splitting interpreted >>> inside a description | Medium | ableset.py parse_locator | Fixed by masking complete annotation scopes before finding transitions |
| Regex matching consumed inner fragments of nested/unbalanced annotations | Medium | ableset.py parse_locator | Fixed by retaining malformed scopes whole, with warnings |

Each issue was reproduced by failing regression tests before implementation.
Existing arrangement spans, tags, metadata/original retention, ignored/orphan
handling, approved bracket fallback and random-string checks continue to pass.
The supplied spec.md remains unchanged; markers.py remains unchanged. The separate
#124 phase modifies the existing Ableton reader's refusal behavior as documented
in that feature; the initial #125 statement that ableton.py was unchanged is
historical, not a claim about this later phase.

Validation: **63 parser/arrangement tests**, **101 combined parser/reader tests**;
full offline repository run **3,127 passed, 16 skipped, 11 deselected**, coverage
**94.92%**. Ruff passed. No actual set or device was used. Formal grammar and
real-set compatibility remain limited exactly as documented; no new interpretation
of unknown escaping or scalar precedence was selected.
