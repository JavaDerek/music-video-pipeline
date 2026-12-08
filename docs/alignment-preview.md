# Alignment preview: check an alignment by eye and ear (#129)

An alignment is a list of times, and the only honest test of a time is whether the word is
sung then. Reading `2:13.40` against a waveform does not settle that; hearing a click land on
the syllable, or watching a line appear as it is sung, does. This matters most for
counterpoint: the second strand of a `[simultaneously]` block is never heard by the aligner,
its times are **derived** (spread proportionally across the spine, or placed between `@on`
anchors; see [lyrics-format.md](lyrics-format.md#interleave-anchors-on-optional)), and the
only check on a derived time is a listener.

`python -m music_video_maker.alignment_preview` writes, for one alignment:

| File | What it is |
|---|---|
| `NAME.srt`, `NAME.vtt` | every aligned line, one cue each, spine and counterpoint together |
| `NAME.spine.srt`/`.vtt` | the spine alone |
| `NAME.counterpoint-N.srt`/`.vtt` | counterpoint strand N alone (one per voice, across blocks) |
| `NAME.words.srt`/`.vtt` | with `--words`: one cue per word, the current word in `[brackets]` |
| `NAME.mp4` | the audio over a plain frame, every track above as a **soft** subtitle stream |
| `NAME.tick.wav` | the audio with a click at each line start of one strand (`--tick`) |
| `NAME.alignment.json` | when it aligned here: the alignment it previewed, reusable with `--alignment` |

Every cue has two lines: the **song time** the line starts at and who sings it, then the
words:

```
0:05.50 Marcus (anchored, 3 anchors)
if there's a time for confession
```

A spine line inside a `[simultaneously]` block says `(spine)`; a counterpoint line says
`(proportional)` or `(anchored, N anchors)`, read straight from the alignment
(`ConcurrentSegment.placement`, `anchor_count`), so a preview can never be mistaken for the
other placement.

## Usage

Align here (the same aligner a run uses; pass the run's `alignment_model_size`, and align
against the vocal stem when the run has one):

```bash
python -m music_video_maker.alignment_preview \
    --lyrics lyrics.txt --singers Dianne,Marcus \
    --audio master.wav --align-audio stems/htdemucs/master/vocals.wav --model-size small \
    --placement both --window 2:08-2:45 --words \
    --out preview --name duet
```

`--placement both` aligns **once** and places the counterpoint twice, writing
`duet-proportional.*` and `duet-anchored.*`: the two previews differ only in placement,
never in what the aligner heard. `proportional` or `anchored` alone writes one set; leaving
it out places the counterpoint as the file says (anchored where it has anchors). Asking for
`anchored` from a file with no `@on` anchor is refused.

Or preview an alignment you already have (this tool's `NAME.alignment.json`, a
`dataclasses.asdict` dump of a `CounterpointAlignmentResult`, or a run's `alignment.json`,
which carries the spine only):

```bash
python -m music_video_maker.alignment_preview --alignment duet.alignment.json \
    --audio master.wav --window 2:08-2:45 --out preview --name again
```

`--singers` names the characters the lyrics' tags use (`--lead` defaults to the first).
`--window START-END` takes seconds or `M:SS` and cuts everything to that section; cue times
in the files then count from the window's start, so they line up with the cut MP4 and WAV,
while each cue's label keeps the song time. `--tick` picks the strand that clicks:
`counterpoint` (the default when there is one), `spine`, `all`, `none`, or a track key such
as `counterpoint-2`. A line that began before the window gets no click.

Exit codes: 0 written, 1 a file could not be written (ffmpeg's own message is printed),
2 bad usage.

## Watching it

- **QuickTime Player**: open `NAME.mp4`, then **View > Subtitles** and pick a track. "All
  voices" is first and marked default.
- **VLC**: **Subtitle > Sub Track**. VLC also opens a sidecar: drag `NAME.srt` onto a
  playing window to see the overlapping cues exactly as written.
- **By ear**: play `NAME.tick.wav`. Each click should sit on the first syllable of a line of
  the chosen strand. Early or late by a beat is easy to hear; on the page it is a number.

Comparing placements: play `duet-proportional.tick.wav` and `duet-anchored.tick.wav` one
after the other. Where an anchored click lands on the syllable and the proportional one
does not, the anchors are earning their keep; where neither does, the spine timing under
them is the suspect, and `[[alignment_override]]` is the fix.

## Why soft subtitles

The ffmpeg Homebrew installs on a Mac is built without freetype and libass: it has no
`drawtext`, `subtitles` or `ass` filter, so it cannot burn text into a frame. Every build
does have the `mov_text` subtitle encoder, H.264 (`libx264`) and AAC, and an MP4 with
`mov_text` streams plays with selectable subtitles in QuickTime and VLC. So the frame is
plain and the text rides beside it, one stream per track.

An MP4 text stream shows one cue at a time, and counterpoint is two lines at once by
definition. So for the MP4 each track is **flattened**: at every instant, one cue holding
every line sounding then, stacked spine first. The sidecar `.srt`/`.vtt` files are not
flattened: they keep one cue per aligned line, and a player that stacks overlapping cues
shows them as written.

## What it does not do

It changes no timing and writes nothing back to the lyrics or the run. It does not judge
where a line *should* land: that is the listener's call, and the fix goes in the lyrics
(`@on` anchors) or the run (`[[alignment_override]]`).
