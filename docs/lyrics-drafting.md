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

## Not done yet

* **Overlap sections.** Proposing a `[simultaneously]` block where two
  strands are present (a two-voice share and a drop in L/R correlation, as
  #128 measured) is not implemented: the transcript alone cannot hear the
  second strand (on the measured song the counter-line was never transcribed),
  so it needs the stereo stem, not this module's inputs. TODO.
* **Interleave anchors.** The draft never writes `@on` anchors.
* **Singer tags beyond first-occurrence copy.** #128's per-window voice
  identity check is untested as a tagger.
* The alignment costs and the 0.75 similarity ratio rest on one song.
