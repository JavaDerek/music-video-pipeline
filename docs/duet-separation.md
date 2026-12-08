# Duet separation: measure stereo placement first (#128)

**General form:** in a song with two or more singers, check where each singer
sits in the stereo field before reaching for a separation model. Separation
models are fed a mono downmix and throw that cue away; a time-frequency split
by stereo position needs no model, and the measurement that says whether it is
worth trying needs no dependency at all.

Implementation: [`music_video_maker/stereo_placement.py`](../music_video_maker/stereo_placement.py).
Everything below is **n=1**: one ~5 min duet (male singer A, female singer B),
measured 2026-12-08 during #101's first real run.

## The problem

One section of the song has a duet line sung by both singers plus an
overdubbed counter-line by singer B that interleaves with it, each phrase
overlapping the other's held note. That is **three vocal parts, two of them
by the same singer**. The aim was one track per singer, so that each could be
aligned and lip-synced on its own. Input: Demucs `htdemucs --two-stems=vocals`
on the master; a 37 s slice (2:08-2:45); all CPU.

## What was tried

| Approach | Result |
|---|---|
| SpeechBrain SepFormer (`sepformer-whamr16k`, a speech model) | both tracks mixed |
| Two karaoke RoFormers via `audio-separator` (lead/backing), on the stem and on the mix | empty lead, or both voices in one track |
| UNMIXX (2026, duets; no licence file, so private evaluation only), whole clip and 4 s windows | listener: "both singers" in the cleaner track |
| MedleyVox community weights (`Cyru5/MedleyVox`: ft_iSRNet / ola / multi_singing) | separates at each moment (two-voice share 0.45 -> 0.09-0.16), but the tracks swap singers over time (permutation) |
| MedleyVox re-sorted per window by voice identity | right voice louder in each track (listener-confirmed), the other "clearly audible" |
| **Time-frequency mask by stereo position**, bins panned right of 0.70 | **two-voice share 0.02**; listener: "mostly her, some faint bleed" |

The right channel alone, unprocessed, was also the first input on which
Whisper recovered counter-line phrases at all.

## Why the models failed

- **Mono downmix.** Every model above takes one channel. The mix engineer had
  put singer A ~10 dB left and singer B ~7 dB right; that is the strongest cue
  in the file, and a mono model never sees it.
- **Three vocal parts, two by one singer.** Two-speaker models assume two
  sources. Here a "voice" track that is right at each instant still has to
  decide, over time, which of three parts it is following; MedleyVox's tracks
  did exactly that wrong (permutation). Lead/backing models assume one lead,
  and a duet has none.
- A transcript that matches one singer's words does **not** show the other
  singer is absent. That misled the first reading of a model's output; listen,
  or use the two-voice check below.

## The measurement

On the vocal stem, over each singer's solo lines (the operator-reviewed tags
give those spans):

| Span | L-R balance | L/R correlation |
|---|---|---|
| singer A solo lines (first 2:45) | +10.2 dB (left) | 0.73 |
| singer B solo lines (first 2:45) | -7.7 dB (right) | 0.84 |
| counter-line section 2:13-2:40 | +3.1 dB | **0.21** |
| the same on the master (not the stem) | +1.6 dB | 0.42 |

One voice panned somewhere gives correlated channels (0.75-0.85 on single
solo lines); two different voices panned apart decorrelate them (0.21). Measure
on the **stem**: on the master the band smears both numbers and the report
says "centre" for both singers.

**Placement can change between sections.** Over the whole song, singer B's
later solo lines (after ~3:00) are not on the right at all: two sit ~37 dB
louder *left* with negative correlation, the rest a few dB left with
correlation ~0.3. Pooled over the whole song singer B reads as centre and the
verdict is NOT SEPARATED. The identity check (below) hears singer B in every
one of those lines, so the tags are right and the mix moved: the arrangement
places singer B differently after ~3:00. The report lists off-side spans so
someone can tell which. Restricting the measurement to the part being split
(`--within 0-2:45`) gives the clean verdict above.

## The two checks that agreed with the listener

Neither is a dependency of this repo; both are how the split was judged and
how the next one should be.

- **Two voices at once.** Spotify Basic Pitch notes; the share of voiced
  frames with two or more distinct pitch classes (octave duplicates
  collapsed). Solo lines 0.00-0.01, the two-voice chorus 0.30, the
  counter-line section 0.45. Not adopted as a dependency: it pulls TensorFlow.
- **Whose voice.** pyannote `wespeaker-voxceleb-resnet34-LM` embeddings (the
  `[diarize]` extra's model) per 1.5 s window, against each singer's solo
  lines. Held-out solo lines 5/5 correct per singer. **Caution:** it misread a
  masked track that legitimately held both singers; trust it on unprocessed or
  lightly processed audio only.

Both agreed with the listener every time they were compared. Neither has been
used to tune the thresholds below. The second is now built in as
`stereo_placement identity` (below).

## Using the tool

```bash
# 1. The report: needs only the standard library.
python -m music_video_maker.stereo_placement report \
    --stereo stems/htdemucs/master/vocals.wav \
    --alignment alignment.json \
    --within 0-2:45 --section 2:13-2:40 --json placement.json

# 2. The split: refused unless (1) says SEPARATED. Needs numpy:
pip install -e ".[stereo]"
python -m music_video_maker.stereo_placement split \
    --stereo stems/htdemucs/master/vocals.wav \
    --alignment alignment.json \
    --within 0-2:45 --window 2:08-2:45 --out-dir sep/
```

- `--alignment` is an `AlignmentResult` dumped as JSON (`{"segments": [...]}`).
  A segment whose `characters` names exactly one singer is that singer's solo
  span; segments two singers share are pooled into a "shared" row. Explicit
  `--span "singer A=0:45-0:51"` spans add to these, or replace them when no
  alignment is given.
- Exit status: `0` SEPARATED (or stems written), `1` NOT SEPARATED (or split
  refused), `2` an error (unreadable file, bad argument).
- The report prints the file it opened (path, size, mtime), each singer's
  balance, correlation, side and consistency, any spans off their singer's
  side, the verdict with its reasons, and the thresholds in force.
- The split writes one **mono 16-bit** stem per singer, `<singer>.<side>.wav`:
  that singer's own channel, keeping time-frequency bins whose pan position
  `|R| / (|L| + |R|)` sits at least `--threshold` (default 0.70) toward its
  side, fully kept from `threshold + --edge` (default 0.05). STFT 2048 / hop
  512, Hann. A stem for listening and aligning, not a master.
- Input is WAV (PCM 8/16/24/32-bit or float, plain or extensible). `report`
  and `split` run no subprocess and call no model.

### Checking the tags against the voices (`identity`)

```bash
pip install -e ".[diarize]"      # pyannote + torch; Python 3.10-3.12
python -m music_video_maker.stereo_placement identity \
    --stereo stems/htdemucs/master/vocals.wav --alignment alignment.json --json identity.json
```

Each singer's solo segments, embedded whole (mono downmix) with the
`[diarize]` extra's `pyannote/wespeaker-voxceleb-resnet34-LM`, are that
singer's references. Every tagged segment is cut into 1.5 s windows (hop
1.0 s, quieter than -40 dBFS skipped); a window is called for the nearest
reference by cosine if it beats the runner-up by 0.05, else undecided. A solo
segment is judged against references that **leave it out**, so a wrong tag
cannot vouch for itself: `agrees`, `contradicts` (most decided windows heard
another singer), `undecided`, or `no reference` (the singer's only solo line).
Shared segments get per-singer window shares and no verdict. Exit `1` if any
segment contradicts its tag. The embedding model is not gated; the attribution
is logged on every load. Same caution as above: on masked or heavily processed
audio it can misread.

### The verdict's thresholds (n=1)

SEPARATED needs exactly two singers with solo spans, each at least **3 dB**
off centre, on **opposite** sides, each with at least **80%** of its solo time
in spans that lean its way by at least **1 dB**. On the measured song both
singers cleared every floor with margin (10.2 and 7.7 dB; 100% each, within
the first 2:45). The floors are set well inside that one song so that a song
placed like it passes and a centred duet does not; where the true line falls
is unmeasured.

## Validated (2026-12-08, CPU)

- Report on the stem within the first 2:45: A +10.2 dB left, corr 0.73; B
  -7.7 dB right, corr 0.84; section 2:13-2:40 corr 0.21: SEPARATED.
  Whole song: NOT SEPARATED (B's later lines, above).
- Split of 2:08-2:45: singer B's stem correlates 0.99999998 with the
  experiment's hand-made 0.70 mask; Basic Pitch two-voice share **0.02**
  (the original slice 0.45), identical to the stem the listener heard.
- Singer A's stem (left) two-voice share 0.13. Nobody has listened to it; in
  this section singer A shares the duet line with singer B, so some of that
  is expected, and it is the less tested half.
- Identity on the whole stem (CPU, ~5 s): singer A 7/7 solo segments agree
  with their tag, singer B 17/18 (one undecided), 0 contradictions.

## Wrong tags planted on real audio (2026-12-08, n=1, CPU)

Same stem, same operator-reviewed alignment (25 solo segments: 7 singer A,
18 singer B). Six solo segments were deliberately re-tagged to the other
singer: three of A's (0:47.6, 0:58.9, 1:33.8) as B, three of B's (0:54.8,
1:41.1, 4:07.3) as A. The last is one of B's lines from after ~3:00, where
the mix moved her. Two ways of planting them:

| Planted | Wrong tags caught (`contradicts`) | Wrong tags undecided | True tags wrongly contradicted | True tags undecided |
|---|---|---|---|---|
| none (baseline) | - | - | 0 of 25 | 1 |
| one at a time (six runs) | **6 of 6** | 0 | 3 of 144 (in three of the six runs: 0:58.9 once, 4:14.3 twice) | 5 of 144 |
| all six at once | **3 of 6** | 3 | **0 of 19** | 7 of 19 |

- **One wrong tag is caught every time.** Each planted alone was contradicted,
  every one at 100% of its decided windows, including the late line where
  stereo placement says nothing useful.
- **Wrong tags dilute the references they are judged against.** With six
  planted, three of singer A's seven solo lines are really B, so A's
  reference is a blend; it stops beating B's by the 0.05 margin and most
  verdicts fall to `undecided` rather than flipping. It failed safe: half the
  planted tags were still caught, no true tag was called wrong, and 10 of 25
  segments went undecided (against 1 with correct tags), which is itself the
  signal that the tags are not trustworthy.
- **The false contradictions are borderline lines.** 4:14.3 is the one line
  undecided even with correct tags; with one reference perturbed it tips.
  Read a `contradicts` as "listen to this", not "re-tag this".
- **Stereo placement is a weak tag checker here.** On the all-six alignment
  its off-side list named 2 of the 6 (B's early right-side lines tagged A),
  missed the other 4 (A's lines tagged B read as on-side once B's pooled
  balance drifted left; the late B line was already left), and listed 6
  correct B lines because of the placement change. It says where voices sit,
  not whose they are; the identity check is the tag check.

Thresholds were not tuned on this: window 1.5 s, hop 1.0 s, margin 0.05 as
built. One song, one stem, one embedding model.

## In `--prepare`

`--prepare` runs the placement report after Stage 1 (after diarization, when
that is on, so it describes the attribution a render would use) whenever
`vocal_stem` is a stereo WAV and at least two singers have solo segments. It
logs a short summary at INFO (verdict, each singer's side and dB, the first
six off-side spans, the reasons) and records the compact form in the prepare
report's optional `stereo_placement` field (`None` from older reports and
whenever it did not run: "not measured", never "not separated").

It is on by default and has no config key: standard library only, ~1 s on the
5 min 16-bit stem above, it reads nothing a render reads and writes nothing
a render reads, so timelines, skeletons and renders are byte-identical with
or without it. Without a stem or a second singer it does not open the audio
(at most a DEBUG line); a stem that is not stereo is found from its header,
and an unreadable one is skipped, never a failed prepare. It never measures
the master: on the mix the band smears both numbers (above). It runs over the
whole song, so on a song whose placement moves it will say NOT SEPARATED, as
on this one; use the standalone `report --within` near the part you mean to
split. On this song's stem it logs (singer names replaced):

```
stereo placement (#128) of .../vocals.wav: NOT SEPARATED -- singer A left +10.2 dB, singer B centre +2.5 dB
  8 span(s) off their singer's side (a wrong tag, a second voice, or a placement change -- listen): singer B [51.86-54.78] -8.0 dB, ... and 2 more
  because: singer B: sits in the centre (+2.5 dB, under the 3 dB floor); singer B: not consistent -- 71% of its solo time leans its way (needs 80%)
```

The identity check is **not** run by `--prepare`: it needs the `[diarize]`
extra (torch), and `--prepare` stays dependency-light.

## Not done

- **Counter-line word timing.** Whisper on the separated counter-line: mean
  word confidence ~0.2, held words squashed to 0.1 s. Line-level spans only.
  Anchoring the counter-line to the operator's overlap notes made placement
  plausible but not more confident, and put one line confidently in the
  wrong pass. The duet line's phrase starts, by loudness on the left channel,
  were exactly one bar apart (3.5 s), and that was more trustworthy than any
  word alignment.
- **Identity in `--prepare`.** Deliberately not wired (see above); run
  `stereo_placement identity` by hand on a duet after tagging it.
