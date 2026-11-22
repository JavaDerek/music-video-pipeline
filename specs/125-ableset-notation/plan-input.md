# Planning input provenance

No plan-input.md was supplied with this feature. See Q125-3 in QUESTIONS.md.
The following constraints are already explicit in the supplied specification
and current build instructions; this file adds no requirements or decisions.

- Stories 1–3 only; pure parsing and arrangement structure, generic tag queries.
- Python 3.10+, existing setuptools/ruff/pytest conventions, Linux, offline tests.
- Tests before implementation; synthetic fixtures with independently authored expectations.
- Keep markers.py and the default Ableton reader behavior unchanged.
- Read the released documentation first and record its exact release and date.
- No sung-section convention, track reading, tempo-map work, device traffic or writes.
- Preserve the supplied spec; record unresolved requirements in QUESTIONS.md.
