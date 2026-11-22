# Current follow-up — 2026-11-21

Fresh review repaired two metadata/text-preservation defects. **63 feature tests**
and **3,127 full-suite tests pass**, coverage **94.92%**. See review.md.
The separately authorised #124 phase now changes ableton.py refusal behavior;
full tempo-layout verification remains blocked. The initial build record below
is historical. All work remains uncommitted on main.

# Session status — 2026-11-21

Verified: released AbleSet Locator Notation read in full, page modified
2026-02-08; official changelog latest listed version **3.1.9**. Documentation
examples and independently written expectations are recorded in research.md and
the synthetic fixture table. WING 3.1 manual was found and read before feature
implementation; evidence is in the shared research ledger. Existing pyproject,
marker contract, Locator reader and synthetic fixture were re-read at HEAD
c7822cb681b88d71d67d4a82df110d30d6377cb7.

Built: issue #125 Stories 1–3: pure raw-string parser, clean fields/original text
and warnings, songs/sections and arrangement spans, separate control points,
non-song setlist entries, orphan/ignored/unrecognised points, generic marker
production and case-insensitive section-tag span queries. Dotted songs remain
songs. +END/transitions/loops/skips do not erase authored arrangement content.
No sung tag convention is chosen; the withdrawn prefix warns as an ordinary name.

Validation: **58 feature tests** and the full offline suite: **3,104 passed,
16 skipped, 11 integration tests deselected**, **94.96% coverage**. Ruff passed.
Hypothesis 6.170.17 exercises arbitrary strings; oversized numeric and malformed
notation cases are explicit tests. markers.py and ableton.py are unchanged.
No actual set, Live, AbleSet or device was used.

Spec Kit **1.4.3**, pinned release commit
980b3d027f4bd7958c35f97f618d854b41320e3f, was trialled in scratch and installed
with Codex skills/sh scripts. Clarify, plan, tasks and implement workflows were
executed using generated skills and prerequisite/setup scripts. Supplied spec.md
is byte-for-byte preserved. Its missing plan-input.md is transparently documented
in Q125-3; the new input note copies only already supplied constraints.

Questions/limits: **Q125-1 answered** preserve ambiguous bracketed/ClyphX-like text
with warnings; documented ClyphX ignoring is deliberately not claimed. **Q125-2**
(sung tagging versus lyrics track) and Story 4 remain held. **Q125-3** asks whether
additional technical input exists, without blocking supplied requirements. Formal
escaping/annotation precedence and real-set compatibility remain unverified;
unknown text is kept and warned instead of guessed. Issue #124 remains untouched.

Work remains uncommitted on main. No push, package publication, visibility change
or pull request. No private spec content was copied; no changes were made in the
source specification repository.
