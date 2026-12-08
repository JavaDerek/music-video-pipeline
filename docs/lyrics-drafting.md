# Drafting a lyrics file from plain lyrics and the vocal stem

**General form:** an operator should hand over the audio and the lyrics in
whatever plain form they already have, and only *correct* a draft. Nobody
should have to write tags, expand repeats or supply timings by hand (#129).
The truth is still the reviewed file, never the draft: lyrics are immutable
truth, and the draft is refused by Stage 1 until a person has read it.

## Usage

```bash
# Transcribe the isolated vocal stem and draft from plain lyrics in one go
python -m music_video_maker.draft_lyrics \
    --stem vocals.wav --lyrics plain.txt --cast "Dianne,Marcus" --out lyrics.draft.txt

# Reuse a transcript you already have (a medium-model CPU transcription of a
# 9-minute stem takes a while; there is no reason to redo it)
python -m music_video_maker.draft_lyrics \
    --lyrics plain.txt --words lyrics.draft.words.json --cast "Dianne,Marcus" \
    --out lyrics.structured.txt

# Also propose [simultaneously] blocks from the STEREO vocal stem
# (needs numpy: pip install -e ".[stereo]")
python -m music_video_maker.draft_lyrics \
    --lyrics plain.txt --words lyrics.draft.words.json --cast "Dianne,Marcus" \
    --stereo vocals.wav --out lyrics.structured.txt
```

`--words` is the `*.words.json` that `--stem` writes (#105). With `--stem`
and `--lyrics` together, the transcription goes to `<out>.asr.txt` /
`<out>.asr.words.json` beside the draft, so it can be reused next time.
`--cast` is optional: without it, the first word of each heading that looks
like a name is taken as the cast name.

## What the plain lyrics may look like

```
Dianne Holloway: The river keeps its secrets well tonight
And every lantern burns a little low
Marcus: I counted all the bridges in the dark
Both: Hold the line and wait for morning
Hold the line until it comes
Liner notes (recorded in the spring)
Dianne: Silver on the water shining
```

* A **heading** is `Something:` at the start of a line where `Something`
  names cast members: the full name, the first name (`Dianne Holloway:` and
  later `Dianne:` both resolve to `Dianne`), or several joined with `&`,
  `and` or a comma. `Both`, `All`, `Everyone`, `Everybody`, `Together` mean the
  whole cast, written `[Dianne & Marcus]`. A colon line that names nobody in
  the cast (`Remember: the night we met`) is a lyric.
* Repeats need not be written out.
* A blank line starts a new section with the same singers.
* Stray lines (a title, a credit) are fine: they are flagged, not deleted.

## What the draft does

The transcript's words are aligned against the operator's words with an
edit-distance alignment that may also jump back to the start of any line, at
a fixed cost. The jump is what a repeat is. Similar words
(`SequenceMatcher` ratio of 0.75 or more, e.g. `freedoms` / `freedom`) count
as heard. Then:

| Step | Written as | Notes |
|---|---|---|
| Headings become tags | `[Name] first line` at each section start | tags are written explicitly on every section, so a forgotten handoff cannot inherit the wrong singer |
| Repeats expanded in sung order | the operator's own words, every time | a section the plain lyrics did not write out gets `#! m:ss NEW -- repeat of "..." (first sung at m:ss) ...; singer [..] copied from its first occurrence -- check who sings it here` |
| Section start times | `#! m:ss` immediately before each section's first line | where its first word was heard |
| Disagreements | `#! HEARD DIFFERENTLY in N of N hearings: you wrote "...", the transcript hears "..."` | only when **every** hearing (two or more) differs at the same word the same way: a substitution, a missing word or an extra word. A single mishearing is never flagged; the `medium` transcript mishears about a quarter of its words. The words are never changed |
| Partial repeats | `#! m:ss only N of M words heard here: a partial repeat?` | the line is written whole; cut it to what is sung |
| Lines heard nowhere | `#! NOT HEARD anywhere in the transcript ...` above the line, in its written place | a credit line, or a line the transcription missed: only a person can tell which, so it is kept |
| Singing that matches no line | `#! m:ss HEARD BUT NOT IN YOUR LYRICS: "..."` | runs of 3+ words only; a line left out of the plain lyrics, a counter-line, or a mishearing |

To accept the draft, read it top to bottom against the stem, correct it, and
delete every line starting `#!`.

## Two strands at once: proposed `[simultaneously]` blocks (`--stereo`)

A transcript follows one voice. Where a second strand sings different words
under it (a counter-line, an overdub), the second strand is never
transcribed, so the words alone cannot find it. The stereo field can, when
the singers are panned apart (check that first: `stereo_placement report`,
[duet-separation.md](duet-separation.md)). With `--stereo`, every drafted
section of 4 s or more is measured on the stem with the same pan split as
`stereo_placement split` (STFT 2048 / hop 512, bins with
`|R| / (|L| + |R|)` beyond 0.70 toward a side, 100-4000 Hz), and proposed
as a block when **both** hold:

| Test | Threshold | Why |
|---|---|---|
| Both sides carry voice in the same frame (each within 12 dB of the frame's total), as a share of voiced frames | 0.30 or more | one voice panned to one side never fills both |
| The two sides' loudness envelopes (dB, 0.1 s smoothing) correlate | under +0.35 | different words rise and fall at different times; a line sung together, or one singer spread across both sides, moves as one |

Plain L/R sample correlation and balance are printed in the note but decide
nothing: on the measured song they were as low on five later one-strand
sections as on the two-strand ones.

The proposal, written where the section was:

```
#! 0:18-0:25 TWO STRANDS AT ONCE? In the stereo stem both sides carry voice together in 67% ...
#! and the two sides rise and fall independently (loudness correlation +0.23, ...). L/R correlation ...
#! The transcript follows the louder left side; the quieter right side carries a strand it did not hear. ...
#! Listen: if only one strand is sung here, delete the [simultaneously] and [/simultaneously] lines ...
[simultaneously]
  [Dianne]
  Silver on the water shining bright
  [Marcus]
  #! second strand: on the right, where Marcus's solo lines sit (0:06); Dianne's never do.
  #! WRITE THE SECOND STRAND'S WORDS HERE: your plain lyrics do not have them. ...
[/simultaneously]
```

* **The spine** is the drafted section, unchanged: your words, its tag, its
  notes. The transcript followed it, so its timing is the measured one.
* **The second strand's side** is the quieter pan side over the section (the
  transcript follows the louder voice).
* **Its singer** is whoever's own solo sections (drafted one-singer tags)
  sit on that side, measured by balance (3 dB, as `stereo_placement`). A mix
  can move a singer later in a song; a singer counts if *any* of their solo
  lines sit there, and the note names them, and names anyone else who also
  sang solo there. Nobody there: the spine's tag, with a note to fix it.
* **Its words** are yours when you wrote them: lines written as their own
  section straight after the spine's lines that the transcript never heard
  (it was not expected to). Otherwise a `#!` line asks for them, and until a
  lyric line stands there, Stage 1 refuses the block, so a block cannot be
  accepted half-written.
* Nothing is proposed without `--stereo`, and when nothing is detected the
  draft is byte-for-byte what it would have been without it (tested).

**No `@on` anchors are proposed.** They were tried on the measured song and
the evidence did not support them. An anchor needs one of two things:

* *a second-strand line start*, to pin that line to the spine word sounding
  then. On the pan-split second strand, loudness onsets come every ~0.5 s,
  word by word, with almost no gaps (the strand fills the spine's gaps by
  design): only 1 of its 4 line starts in the first pass showed as a dip
  followed by an onset;
* *a second-strand word* for a spine line to start on. The spine's phrase
  starts are trustworthy (one bar apart, and the transcript agreed within
  ~0.1 s), but the operator's plain lyrics had neither the second strand's
  words nor line breaks at those phrase starts: of the three anchors in the
  operator's own notes, one falls on a written spine line start.

Anchors stay something a listener writes; the drafted block is the place to
write them.

## Measured (2026-12-08, one ~5 minute duet, existing `medium` transcript)

Scored against the operator's final reviewed file. The final file holds two
`[simultaneously]` blocks for an interleaved section (a duet line and an
overdubbed counter-line) that this drafter does not produce.

| Measure | Result |
|---|---|
| Sections, in sung order | 19 drafted; all 17 sections outside the two `[simultaneously]` blocks in the right order, and the interleaved section's two passes drafted at the blocks' places |
| Unwritten repeats found | 8 (3 chorus, 1 interleaved section, 1 single line, 3 outro), none misplaced |
| Lines | 52 drafted (51 once the stray line is deleted) against 63 final (47 outside the blocks) |
| Lines matching the final file in order | 44 (40 byte-for-byte; 4 more differ only by a typographic apostrophe the operator's plain text had and the final file does not) |
| Singer tag right, on those lines | 42 of 44: the only miss is one section, the second outro repeat, where a second singer joins (first-occurrence copy cannot know) |
| Disagreements flagged | 3, of which 1 real (`If you want your freedom` vs heard `if you want freedom`, 4 of 4 hearings: the operator later took the transcript's version). The 2 false ones: `isn't` heard as `is` (3 of 3) and `led` heard as `late` (2 of 2) |
| Partial final repeat | flagged (`only 4 of 10 words heard`); the final file cut the line to those 4 words |
| Stray credit line | flagged NOT HEARD, kept in place |

## Measured: two strands (2026-12-08, the same song, n=1)

`--stereo` on the htdemucs vocal stem, against the operator's final file
(two `[simultaneously]` blocks over ~2:13-2:40, the spine tagged as both
singers, the second strand one singer, panned right):

| Measure | Result |
|---|---|
| Blocks proposed | 2: 2:13-2:26 and 2:26-2:40, the two passes, matching the final file's two blocks |
| False proposals | 0 of 17 other sections, including the 8 after ~3:00, where the mix moved one singer to the other side (plain L/R correlation -0.15 to +0.36 there; the true blocks +0.19 / +0.22) |
| Margins | both-sides share 0.43 / 0.43 vs 0.01-0.12 for solo lines; loudness correlation +0.07 / -0.03 vs +0.73 to +0.85 for every other section with both sides active |
| Second strand's singer | right (the singer whose 3 early solo lines sit right; the other singer's never do) |
| Second strand's words | not in the operator's plain lyrics: a `#!` asks for them. With them added as a section after the spine, both blocks carried them, and nothing else changed |
| Rest of the draft | byte-identical outside the two blocks |

## Not done yet

* **Two strands on a centred mix.** The detector needs the strands panned
  apart. Two singers both in the centre give it nothing; a two-voice pitch
  count (#128's Basic Pitch check) would, and is not a dependency here.
* **Interleave anchors.** The draft never writes `@on` anchors (above).
* **Singer tags beyond first-occurrence copy.** #128's per-window voice
  identity check is untested as a tagger.
* The alignment costs and the 0.75 similarity ratio rest on one song.
