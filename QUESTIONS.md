# Questions

## Q125-1: ClyphX versus unknown bracketed text (answered 2026-11-21)

The released Locator Notation page (modified 2026-02-08, read 2026-11-21)
says ClyphX locators are ignored. The supplied specification also says to keep
bracketed text that is neither a duration nor a colour. The documentation does
not define how to distinguish an unknown attribute from a ClyphX identifier.

Options: (A) preserve unknown bracketed text with a warning; (B) ignore every
locator starting with an unknown bracketed identifier; (C) establish a ClyphX
detection rule from additional primary evidence before classifying these.
Recommendation: C; preserve the text and report the ambiguity in the meantime,
as the specification requires. No ClyphX compatibility claim is made.
Answer: preserve with a warning. Implement that fallback; do not claim ClyphX
compatibility. This resolves the implementation question and documents a deliberate
compatibility limitation. Source: https://ableset.com/docs/locator-notation#ignored-locators.

## Q125-2: How should sung sections be identified? (answered 2026-12-25)

Options: section tags using a name chosen by the owner; a lyrics track.
Recommendation: inspect an authorised set before deciding. This does not block
generic tag queries; no sung tag or prefix is introduced. Track reading is held.
Answer: a tag on the section Locator, `> Verse 1 #sing`. The `Sing:` prefix stays
withdrawn. Implemented as `ableset.sung_spans` against the documented notation; no
real set has been read. Track reading is still held.

## Q125-3: Missing supplied plan input (open, non-blocking)

The supplied feature directory contains spec.md only. Options: provide a separate
plan-input.md; use the specification and current build instructions as the entire
technical input. Recommendation: the latter if no additional decisions exist.
The feature's plan-input.md records only those already supplied constraints;
it does not claim to be an original supplied file.

## QH-1: Location of the separate Huey repository (answered 2026-11-21)

No checkout was found in the working-repository directory or the home-directory
search (depth four). The queried repository was not accessible through the
connected GitHub account. Options: provide an existing checkout path; provide an
accessible owner/repository to clone; explicitly request creation of a new local
repository. Recommendation: provide the intended existing repository. Blocks all
Huey repository changes until access works. Answer supplied: https://github.com/JavaDerek/Huey.
Resolved: cloned successfully with local Git; the separate repository is in use.

## T124-1: Independently verified current Live tempo layouts (blocked)

The current offline phase is authorised. Latest stable verified on the vendor's
release notes: Live 12.4.16, released 2026-10-30. Public project notes corroborate
target-ID envelope joins but supplied no inspectable latest-version saved set
and reference timing pair meeting FR-009. Tempo-leader clips are an additional
documented tempo source whose file representation is unverified.

Options: obtain independently saved synthetic 12.4.16 constant/step/ramp/leader
probe sets with reference times; obtain vendor schema evidence and independent
fixtures; explicitly approve a narrower research assumption. Recommendation:
obtain the synthetic probe set pack. No assumption has been approved or selected.
Blocks: complete Story 0 layout coverage and successful step/ramp conversion.
The known override bypass and numeric-validation failures can be fixed without
adding a new XML search or claiming version compatibility.

## T124-2: Saved curve interpolation and duplicate-event semantics (blocked)

Vendor documentation establishes curved automation, not an XML curve equation
or duplicate-time precedence. Options: obtain independent saved probes plus
reference times; use an explicitly approved synthetic mathematical model.
Recommendation: saved probes and references. No duplicate precedence, sentinel
interpretation or saved-ramp interpolation is chosen. Blocks Stories 1–2 schema
support. No pure conversion code is started ahead of full Story 0 verification.
