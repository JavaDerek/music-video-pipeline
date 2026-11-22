# Refusal repair contract

No new API. `read_ableton_locators(path, *, tempo_bpm=None)` and
`AbletonLocatorSource.read()` retain return types and valid constant-tempo results.
Every AbletonError raised during tempo reading propagates; an override never
recovers from it. Error text explains the restriction. Missing tempo now refuses
even with an override because absence of automation has not been established.

Numeric validation rejects nonfinite/nonpositive BPM, nonfinite/negative beat
positions and nonfinite converted seconds. No partial marker list is returned.
Saved tempo layouts and curve coverage remain unverified; this repair must not
claim that every current-version automated set is detected. A fresh source-derived
refusal contract replaces this limited one when FR-009 is met.
