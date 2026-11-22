# Live tempo evidence for issue #124

Read directly on 2026-11-21. Research only: no repository edits, Live installation,
accounts, paid downloads, device access, fixture redistribution or client run.

## Exact target

Confirmed from the official [Live 12 release notes](https://www.ableton.com/en/release-notes/live-12/):
**12.4.16**, released **2026-10-30**, is the newest stable listed release.
The official [Live 13 announcement](https://www.ableton.com/en/blog/live-13-is-coming/)
says public beta now and stable release in early 2027. Live 13 is excluded by the
release policy. The actual HTML was downloaded and relevant passages read, not
just search snippets.

## Vendor behavior versus file layout

The official [Live 12 Automation manual](https://www.ableton.com/en/live-manual/12/automation/),
sections 26.7 and 26.9.1, describes tempo automation in the Main track, straight
and curved breakpoint segments, and tempo-envelope editing. It does not publish
the `.als` XML paths, curve-control encoding or an equation proving how a saved
segment maps BPM against beat position.

The official [clip tempo manual](https://www.ableton.com/en/live-manual/12/audio-clips-tempo-and-warping/),
section 9.1.4, establishes another constant-tempo hazard: a tempo-leader clip can
drive Set tempo from its Warp Markers. If multiple leader clips play, the
bottommost playing track wins. Generated Main-track tempo automation follows
those clips. A constant-tempo proof must cover these cases or explicitly refuse
them until their stored representation is verified.

The official [CuePoint reference](https://docs.cycling74.com/apiref/lom/cuepoint/)
identifies Locator positions as beats. The [Song reference](https://docs.cycling74.com/apiref/lom/song/)
describes current_song_time in beats and tempo in BPM. These are runtime API
contracts, not proof of a specific XML layout or safe runtime operations.

## Independent implementation evidence

### Ableton Warp Grid — MIT, no set fixture found

Pinned commit: **9e8f9aae4af432c9ef18bfe3aae1246210c49365**, dated 2026-11-03.
Read [format notes](https://github.com/vividfeverdreams/ableton-warp-grid/blob/9e8f9aae4af432c9ef18bfe3aae1246210c49365/references/als-format.md),
[README](https://github.com/vividfeverdreams/ableton-warp-grid/blob/9e8f9aae4af432c9ef18bfe3aae1246210c49365/README.md),
[helper source](https://github.com/vividfeverdreams/ableton-warp-grid/blob/9e8f9aae4af432c9ef18bfe3aae1246210c49365/scripts/als_tools.py),
[synthetic generator](https://github.com/vividfeverdreams/ableton-warp-grid/blob/9e8f9aae4af432c9ef18bfe3aae1246210c49365/tests/make_synthetic.py)
and [licence](https://github.com/vividfeverdreams/ableton-warp-grid/blob/9e8f9aae4af432c9ef18bfe3aae1246210c49365/LICENSE).

Its author's notes claim checking Live 12.4.16, schema `12.0_12402`. They describe
joining `Tempo/AutomationTarget@Id` to the Main-track envelope's
`EnvelopeTarget/PointeeId` and an initial event at beat -63072000. The repository
has no `.als` or XML set fixture. `make_synthetic.py` generates WAV drum takes;
it does not generate independently inspectable Live-set tempo fixtures.
Its patching code was not run or reused. This is useful corroborating research,
not satisfaction of FR-009 by an independently inspected target-release set.

### LYNX — AGPL-3.0, corroboration but no target tempo fixture found

Pinned commit: **88ec555ea2bce9714c92707cc06a5abfd317c900**, dated 2026-11-20.
Read [format notes](https://github.com/Ka1-S/LYNX-SHARE/blob/88ec555ea2bce9714c92707cc06a5abfd317c900/docs/analise/ALS_FORMAT.md),
[importer tests](https://github.com/Ka1-S/LYNX-SHARE/blob/88ec555ea2bce9714c92707cc06a5abfd317c900/tests/AlsImport175aTests.inc)
and [licence](https://github.com/Ka1-S/LYNX-SHARE/blob/88ec555ea2bce9714c92707cc06a5abfd317c900/LICENSE).

The notes distinguish observations of shipped sets from observations made using
Live 12.4.16. They corroborate the Main-track target-ID join, initial sentinel,
and possible curve-control attributes. Their illustrative root uses older
`12.0_12117`/12.1 development metadata. The importer tests explicitly author
minimal synthetic sets themselves (`Creator="test"`); the inspected test's Main
track has a manual tempo and empty envelopes. No saved `.als` file was found in
the public tree, and no publicly available latest-version tempo step/ramp probe
file with a recorded Live timing reference was located. No LYNX code or fixture
was copied into the MIT repository and no binary was built or run.

### Tempo Map Export Lite — no reusable licence shown

Read the author's [device page](https://maxforlive.com/library/device/17113/tempo-map-export-lite-tempo-automation-to-csv).
Version 1.0 claims testing on Live 12.4.16/macOS with Max 9.1.5. The author says
ramps are straight in beats. The listing says licence None and offers no
independently inspectable saved-set/reference pair. No device was downloaded or
run. The claim cannot establish general ramp compatibility or permit code reuse.

## What remains Unknown / blocked

**FR-009 is not met.** These searches found helpful first-party project reports,
but not an independently authored, redistributable synthetic set/reference pair
that we could inspect and establish was saved by, or validated against, 12.4.16.
The exact accepted constant/step/ramp layouts, treatment of duplicate time points,
curve semantics, tempo-leader serialization and sufficient proof that a file has
no tempo changes remain unverified. Self-authored fixture code cannot close this.

Do not label a new XML search as target-version verified solely because it
matches these notes. Source code can defensively refuse known hazards; that does
not establish complete layout coverage. In particular a supplied tempo_bpm must
not recover from an automation/unknown-layout refusal.

Suggested question, without selecting an answer: obtain a small synthetic test
pack saved by Live 12.4.16 (constant; stepped; straight ramp; curved ramp; tempo
leader; explicit Locator beat/seconds references), or accept a documented and
narrow independent-research assumption before claiming support. Recommendation:
obtain the saved synthetic pack; keep successful current-version file conversion
blocked until evidence satisfies the supplied contract.

## Independent mathematics that does not assert Live compatibility

For an explicitly supplied positive BPM step map, each segment contributes
`60 * delta_beats / bpm` seconds. For a mathematically specified linear BPM ramp
`b(x)=b0+k*x`, its contribution is `60/k * log1p(k*x/b0)`, with the constant limit
when k=0. This is calculus, not evidence that any particular Live curve uses
that equation. A standalone numeric API can name its interpolation explicitly;
unknown saved ramp forms must remain refused. Existing constant-tempo arithmetic
must retain its current operation ordering if exact backward equality is required.
