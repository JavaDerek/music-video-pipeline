# Spoken-script guide

How to author a dialogue-led video (two or more people talking, no sung master)
so the render does what the script says. The companion of
[`shot-writing-guide.md`](shot-writing-guide.md), which covers music-video shot
lines; this one covers the *spoken* case, where the voice is a separate track and
the cast talks to each other.

Everything here is enforced, not advised:
[`music_video_maker/spokenscript.py`](../music_video_maker/spokenscript.py)
refuses a script that breaks a rule, before any GPU time is spent.

```bash
python -m music_video_maker.spokenscript my_script.toml   # 0 clean, 1 errors, 2 unreadable
python -m music_video_maker.spokenscript --for-render my_script.toml   # also: every still exists
```

**General form: a render takes hours and reports nothing about what it got wrong.**
A first end-to-end render of a hand-written 19-clip dialogue piece (several
characters per clip, about eight GPU-hours) failed in six ways, and every one was
readable from the script text alone. Each rule below is one of those failures turned
into a field and a refusal.

## The shape of a script

A cast, and an ordered list of shots. Every shot has **one speaker at most**, and the
speaker's words are a `line` that a separate voice stage speaks; the video model is
given a description and the finished audio, never the words as prose.

```toml
[script]
era = "pre-industrial"
style = "Warm natural light, handheld, a market square at dusk."

[cast.mara]
name = "Mara"
garment = "undyed linen tunic with a rope belt"
appearance = "weathered woman in her forties, grey-streaked braid"
voice = "low, dry, unhurried"

[setup.stall]                    # one camera angle: every shot on it starts from its still
characters = ["mara"]            # who the still shows
posture = { mara = "standing" }  # how the still shows them
still = "stills/stall.png"       # relative to this file; may be absent while authoring
framing = "close"                # face | close | medium | wide; required if anyone speaks here

[[shot]]
id = "s1"
seconds = 6
characters = ["mara"]            # everyone in frame, speaking or not
speaker = "mara"                 # at most one, and must be in `characters`
line = "We open at dawn."        # the voice track's words, not the video prompt's
text = "Close on Mara at her stall, hands on the counter."
posture = { mara = "standing" }
setup = "stall"
[shot.delivery]
pace = "measured"
pitch = "low"
volume = "normal"
pause_before = 0.4
```

A silent reaction shot has no `speaker`/`line`/`delivery`. A scene with several people
talking is several shots, cut together; the cut is the edit, not something the model
is asked to perform.

A person in frame with no line is told to stay silent. `compose_generation_prompt` puts the
repo's sentence for it ahead of the cast ("Wordless passage: the character stays silent
throughout this shot", or "the characters stay"), because with nothing said the model decides
what the mouth does: a seated person alone in an establishing shot rendered with their lips
moving. Do not add "mouth closed" or "not speaking" to `text`. There is no negative channel to
carry a denial (#73), and naming facial anatomy draws the camera and the motion to it (#74); say
what the person is doing instead. `silent-shot-names-speech` warns when a shot with people and no
line says mouth, lip or lips, or denies speech ("not speaking", "doesn't talk", "without
speaking", "says nothing"). "Silent" is the positive form and is not flagged.

## One speaker per generated shot

When two or three faces share a clip and two voices are supplied, the model decides
which face the voice belongs to, and it does not decide reliably: in the failed render
one character's line came out of another's face, and in another clip a character
walked in who had no business there. Binding is a property of the *shot*, so it is
solved there. A shot's `speaker` must be in `characters` (`speaker-in-shot`), and a
`speaker` without a `line`, or the reverse, is refused (`speaker-line-pair`).

Cut to whoever is talking. A "wide shot with everyone" is a silent establishing shot
or an ambient one, not a place for dialogue.

## Delivery is data

The failed render's prose directions ("flat", "annoyed", "hopeful") produced the same
intonation on most lines, and for a comedy that is fatal: a joke is a contrast between
two ways of saying something. Nothing in a speech stage reads an adjective. So a spoken
line needs a `delivery` table from a closed vocabulary:

| field | values |
|---|---|
| `pace` | `slow`, `measured`, `normal`, `brisk`, `fast` |
| `pitch` | `low`, `mid`, `high` |
| `volume` | `whisper`, `soft`, `normal`, `loud` |
| `pause_before` | seconds of silence before the line (default 0) |

`delivery-missing` is an error. Two further checks report, but do not refuse, because
whether a reading is funny is a human call: `delivery-flat` fires when adjacent lines by
different speakers share one delivery, and when more than 60% of a script (five lines or
more) shares one. A pause is the cheapest comic tool there is; a deadpan answer to a
loud question is `soft`/`low` after a `pause_before` of a second.

`line-too-long` is arithmetic: words divided by the pace's words-per-second, against the
shot's seconds minus the pause.

A finished line must also fit one generation: at most 362 frames less the tail, about 14.6 s of
speech, and a longer one is refused at render time. Split it at its pauses, one shot per piece:

```bash
python -m music_video_maker.linesplit lines/s1.wav --out-dir lines/split --ids s1a,s1b \
    [--max-seconds 14.5] [--min-pause 0.25] [--noise-db -35]
```

It finds the pauses with ffmpeg's `silencedetect`, cuts in the middle of the one nearest the
middle of what remains, trims each piece to a short margin of silence, and writes mono 48 kHz
16-bit WAVs named for the shot ids. It writes nothing if the number of ids is not the number of
pieces the line needs, or if a stretch that is too long has no pause in it. Dividing the `line`
text between the new shots is yours.

**Pace is a measurement, not a feeling (#122).** The first table guessed normal 2.6 and brisk
3.1 words per second. The baseline engine, over 68 lines of one piece, spoke 2.09 overall:
slow 1.64, measured 2.39, normal 2.01, brisk 2.14, fast 2.95. So every author's arithmetic was
20-30% fast, the cut ran 6.3 min against a 4 min target, and the viewer said "people talk about
30% faster than this". The default table is now those measured rates. Note that it is not
monotonic: that engine barely separates `normal` from `brisk`. Three script fields close the
loop:

```toml
[script]
target_seconds = 240          # the cut's intended length; `runtime-over-target` warns past it
tail_seconds = 0.5            # what the cut keeps after each line's last word (default 0.5)
pace_wps = { normal = 2.4 }   # your engine's own rates; unnamed paces keep the defaults
```

Before rendering, the lint estimates the runtime from the words, the pace table, the tails, the
pauses and the silent shots' own `seconds`. Once the lines are synthesized,
`python -m music_video_maker.spokenscript script.toml --lines lines/` measures each pace from the
finished WAVs, prints a `pace_wps = {...}` line to paste back, and reports the cut's runtime
against the target. Still open: setting an engine's speed to hit a stated rate (that needs the
synthesis interface, #119), and whether comic pacing wants lines that overlap.

## Say the clothes, once, per character

Written as "tunic" in some prompts and left to chance in the rest, a period cast came out
in a modern button-down. This is the repo's rule that a property which must hold across
the whole video needs its own field. With an `era` set, every cast member needs a
`garment` (`garment-missing`), and a list of terms that cannot exist in that era is
refused wherever it appears, in the cast and in every shot's prose (`wardrobe-term`).
`pre-industrial` ships with a short, unambiguous list (button, collar, shirt, jeans,
zipper...); add your own with `banned_terms`. An unknown `era` warns (`era-unknown`)
rather than silently checking nothing.

State the garment's **opening**, not only its name (`garment-opening-unstated` warns when a
garment never says "round neck", "wrapped" and so on). A second render's portraits said
"tunic" and still came out with real buttons on a placket, because an image model fills an
unstated opening with the commonest one. `compose_portrait_prompt` is the one way to build a
cast image's prompt: it states the garment, the script's style and the era's lock (for
`pre-industrial`: a pullover tunic with a plain round neckline and no front opening, naming
slit, placket, buttons, toggles and collar as absent), and a cast member can replace the lock
with their own `wardrobe_lock`. Use it, so a portrait cannot omit what the linter checks.

The check is on text. It cannot see a rendered portrait: **zoom into the neckline of every
generated cast image at full size before spending video time on it**. At contact-sheet size a
buttoned placket and a plain slit look identical; at full size, two buttons were plain.

## State every posture, and mark every change

Left unsaid, posture is re-decided for each clip: people stood, sat, stood and sat
between cuts. Every character in frame needs a `posture`
(`standing`, `seated`, `kneeling`, `walking`, `lying`, `crouching`; `posture-missing`), and
a change from the last shot that character appeared in must be explained by the later
shot's `transition` (`posture-change-unmarked`):

```toml
transition = "Mara sits down on a stool"
```

## Cut between setups, not places

**General form: a cut back to an angle the audience has seen must open on what they saw,
and a prompt cannot make that true.** The second render cut back and forth between a few
angles (one speaker, the other, the first again), and every shot, rendered alone from a
portrait and a prompt, invented its own hillside, its own neighbours and its own posture. A
viewer read every cut as the camera jumping somewhere new. The script asked for nothing
else: it had one location for the whole piece, so no check on locations would have fired.

So the unit of continuity is the **setup**, one camera angle, and each setup has one
**still**, the frame every shot on it starts from:

* every shot names its `setup` (`setup-missing`, `unknown-setup`);
* the setup lists who is on its still, and the shot's speaker must be one of them
  (`setup-speaker-unframed`): the still is the shot's first frame, so it must carry the
  speaker's face, the same lesson as the chained path's seed frame;
* nobody may be in a shot who is not on its still (`setup-character-not-on-still`), and
  nobody may be in a posture the still contradicts (`setup-posture-mismatch`). The still
  decides, so a shot that needs someone seated who stands on the still needs another setup;
* a setup with no still warns while authoring and is an error with `--for-render`, which
  also requires the file to exist (`setup-still-missing`). A declared setup no shot uses
  warns (`setup-unused`);
* a setup anyone speaks on states its `framing` (`setup-framing-missing`; `wide` warns,
  `setup-framing-wide`), and the render composes the repo's framing sentence for it into
  every shot on the setup.

**The still fixes the first frame; the framing sentence keeps the camera there.** Started
from a head-and-shoulders still, one speaker's camera pulled back through every shot, his face
going from 200 px of 480 to 61-102 px by the end, until a viewer saw "him not talking at all".
Measured on his two shots at two seeds each, everything else identical:

| | camera | longer line (2.6 s) | short line (1.4 s), SyncNet offset |
|---|---|---|---|
| still only | pulled back, 4 of 4 | 0 of 2 in sync | -15, -14 |
| + the still also pinned at the last frame | held | 2 of 2 | -15, -15 |
| **+ the `close` framing sentence** | **held or pushed in, 4 of 4** | **2 of 2** | **0, -1** |
| + both | held | 2 of 2 | -1, -15 |

A viewer watched the cuts and called both framing versions great and both still-only versions
broken. Pinning the last frame held the camera too, but lost the short line both times, so it
is not done. The other speaker never needed it: his shot text said "medium close-up ...
seated", and his camera pushed in.

Measured on three cut-backs to two setups, 30 renders, everything else identical: started
from the still, a shot's first frame scored 3.7-5.0 from it (ffmpeg thumbnail, mean absolute
difference, 0-255); rendered without it, 27.6-44.3, the closest being the still's own source
shot at another seed (14.7). The two setups' stills are 33.0 apart, so an unanchored cut-back
looked as unlike its own setup as a different setup does. Without the still the cut-backs
also dropped the people the script put beside the speaker. Check a render the same way:

```bash
python -m music_video_maker.setupmatch stills/stall.png takes/s1.mp4 takes/s7.mp4   # 1 on a mismatch
```

Cutting a lot is not the defect, and there is no limit on it: a quick back-and-forth can be
the joke. Name a few setups per scene, keep each person's eyeline the same way on every
return, and hold a speaker longer where the timing allows.

## Give every speaker a voice of their own

A voice taken from the video model's own audio gave every character the same voice. Put each
speaking character's synthesis voice id in `tts_voice`: two characters sharing one is an error
(`voice-shared`), and a speaker with none while others have one warns (`voice-missing`).
`voice` stays the prose description of what you are aiming for. Audition the voices on the
script's own hardest lines before authoring against them: a voice that cannot do a given
character is found in a minute with a synthesis engine and a day later in a render.

## Cast who is in frame, and no one else

A character named in a shot's prose but missing from its `characters` is a person the
model invents or imports from the previous shot (`unlisted-character-in-text`). List
them, with a posture, or stop naming them. More than four people in one shot warns
(`too-many-visible`): faces and postures blur in a crowd, so a crowd is a silent wide
shot.

## The prompt reads itself aloud

A video model that makes speech will speak what it is given. "Scene, 12 seconds:" and
"use it exactly for his lines" were both read out as dialogue. `compose_generation_prompt`
builds a prompt from description only (style, who is in frame with posture and garment,
then the shot's `text`) and never includes the `line`; `lint_generation_prompt` refuses
the two measured patterns. Also refused: quoted speech inside `text`
(`dialogue-in-prose`), which invites the model to say it. Put no label, duration or
instruction ahead of the description, and no dialogue in it.

## Rendering a single-speaker shot

`music_video_maker/spokenrender.py` renders a script that passes `--for-render`, one shot at a
time on the local graph, and cuts it together:

```bash
python -m music_video_maker.spokenrender my_script.toml --lines lines/ --out out/ \
    --h3-authorization license/minimax_h3_authorization.pdf [--only s7,s8] [--seed N]
```

**Finding a setup (`--no-anchor`).** Every shot starts from its setup's still, so before a
setup exists something has to make that still, with the speaker as the person in their portrait.
An unanchored render does it: nothing is pinned at frame 0, the stills need not exist (every
other `--for-render` check still applies), no take is compared with a still, and
`provenance.json` records `"anchored": false`.

1. Render one shot unanchored, at the setup's `framing`:
   `--only s1 --no-anchor --no-assemble`.
2. Look at it and take a frame.
3. Crop the frame so the speaker's face is about 200 px of 480 tall, and save it as the setup's
   `still`.
4. Render normally.

Crop, do not re-prompt: the prompt does not set how large a person is (see "Set the speaker's
face size on the still" below). A shot with nobody in it has only its still to refer to, so it
cannot be rendered unanchored until that file exists. `--sync` still works, but do not expect an
unanchored take to pass it: a line given only as a reference passed 0 of 15 times.

**Retakes (#123).** `--only s7` re-renders s7 and still cuts the whole script: every other shot
uses its take in `out/takes/<id>.mp4`, re-checked with `setupmatch`. If any of those shots has
no take on disk, the run is refused before any GPU time and names them; pass `--no-assemble` to
try a few shots without a cut. A retake never loses the take it replaces: the old one is kept
as `out/takes/<id>.seed<N>.mp4` (N the seed it was made with), and `provenance.json` records the
new seed with `replaced_take` / `replaced_seed`. To retake at a new seed, pass a different
`--seed` with `--only`. `--assemble-only` renders nothing and re-cuts the takes on disk.

**Take scoring (#119).** `--sync SYNCNET_ROOT [--retakes N]` scores each speaking take
with SyncNet against the padded line it was conditioned on, as it lands. A flagged take is
retaken at the next seed generation, up to N times; the take it replaces is kept. If every
attempt is flagged, the nearest miss (smallest offset, then confidence) is moved back into
place from the archive, not re-rendered, and `provenance.json` records its seed, its score,
`sync_attempts` and `kept_nearest_miss`. A take with no face is reported and never retaken.
SyncNet's 3.0 confidence floor flags short lines a viewer passed (#120); `--confidence-floor`
lowers it, deliberately, after looking. `--sync-span` scores only the part of each take
that carries the line (its speech plus 0.3 s, never under 3 s) instead of the padded tail;
SyncNet's offset on a 3 s span agreed with the full take on 18 of 21 takes (#120), and a
span's confidence runs high, so judge it on the offset.

**Ambience and loudness (#119).** Three `[script]` fields finish the cut:
`ambience = "audio/room.wav"` loops a room-tone bed under the lines at `ambience_db`
(default -24 dB), and `loudness_lufs = -16` normalises the whole mix to that integrated
loudness (EBU R128, single-pass `loudnorm`, true peak -1.5 dBTP). With either set, the plain
concatenation is kept as `spoken_cut_unmixed.mp4` and the finished `spoken_cut.mp4` copies
its picture untouched. `--for-render` refuses an ambience file that does not exist. The
-24 dB default is a common starting point for room tone, not something measured here.

`lines/` holds one finished WAV per spoken shot, named `<shot id>.wav`, made by whatever
synthesis engine you chose (not this module's job yet). Each shot gets the speaker's
`portrait` first among its reference images, the line as reference audio, and its setup's
still and the same line pinned at frame 0. Every take is checked with `setupmatch` and recorded
in `out/provenance.json` as it lands; `out/spoken_cut.mp4` is the cut, with the finished lines
as its only audio. It exits 1 if any shot failed to open on its still. It is `local_h3` only,
so the authorization lock applies, and it takes custody the way a render does: a free-VRAM
pre-flight first, `POST /free` however it ends. Not built yet: line synthesis, a vision
check on rendered shots.

These are the lessons it encodes:

- **Start from the setup's still and pin the finished line to it.** On the local graph
  (`MiniMaxH3ReferenceToVideo` as before, then `MiniMaxH3AddGuide` with the still as `image`
  and the padded line as `audio`, both at `frame_idx = 0`, feeding the guider), measured over
  three shots and two seeds: the line given only as a *reference* audio passed SyncNet 0 of
  15 times (offsets up to 15 frames), the still alone 0 of 6, the still with the line pinned
  3 of 6 plus one at offset 0 and confidence 2.7. A viewer agreed with the meter on which
  speaker was in sync. The hosted path has not been tried this way.
- **Set the speaker's face size on the still, by cropping it.** One speaker stayed out of sync
  in every arm: his still was a wide frame with others in it (face 89 px of 480 tall). A
  re-generated still with the repo's `close` framing sentence came back waist-up (115 px) and
  did not fix it; the same still *cropped and enlarged* to head-and-shoulders (210 px) brought
  the timing to offset 0 or -1 on three of four takes, and a viewer called one of them
  perfect. The prompt did not set the size; the pixels did, as #97 found for sung chunks. The
  speaker who synced from the start had a 150 px face.
- **SyncNet's confidence floor fails takes a person passes.** Both shots the viewer called
  perfect scored offset 0 and -1 but confidence 2.35 and 1.59, under `syncscore`'s 3.0. On
  short single-speaker lines read the offset, and look before trusting the verdict.
- **Drive the mouth with the finished line.** Reference image of the speaker plus the
  synthesized line as the reference audio, one face and one voice per generated shot. The
  hosted and local reference-to-video paths both return the reference audio unchanged, so the
  voice track you assembled is the voice track you ship; discard everything else the model
  generated.
- **A short line still renders at the model's frame floor.** Quantize the work, not the cut
  (`boundary_overrun`'s principle): render the grid-valid length, then trim the shot at the edit
  to the last word plus a short tail. Padding the audio with silence to reach the floor leaves
  the mouth moving over nothing (#103, #107).
- **A pause is the edit's, not the audio's.** The model starts the mouth at frame 0, so leading
  silence in the audio is a mouth moving before the voice. Hold the shot's first frame for the
  pause instead.
- **Score a speaking take by whether the speaker's face is there** (a plain face detector over
  twelve frames) and retake the worst until the deadline; a speaker turned away or missing is
  the common failure, and it needs no model to find. Sync scoring is the next instrument.
- **Anything a person is "supposed to look at" needs a first look at the first shot.** Check
  one rendered speaking shot (identity, clothing, mouth) before releasing 80.

## Driving the renderer from another program

General form: a renderer that another program drives must be able to say what it is about to send
before it sends it, name the job before the server does, and be stopped at the last step.

A person can watch a render and start it again. A program has to prove afterwards what each take
was made from, and must never start a job twice because a reply went missing. None of what
follows changes a run that does not ask for it, except that every run now writes
`out/requests/<shot id>.json` and records more in `provenance.json`.

### State a shot's seed and job token: `--jobs`

```json
{"shots": {"s7": {"seed": 1234, "token": "3f2b8c1e-9a4d-4c7e-b1a2-6d5e4f3a2b1c"}}}
```

```bash
python -m music_video_maker.spokenrender my_script.toml --lines lines/ --out out/ \
    --h3-authorization license/minimax_h3_authorization.pdf --jobs jobs.json
```

Either key may be left out, and so may a shot. A shot with a stated seed renders with exactly
that seed; the others keep the derived one (`--seed` plus the shot's place in the script), so
inserting a shot earlier moves theirs and not yours. A seed is a whole number below 2**32
because the server honours only the low 32 bits: two seeds that differ above them are the same
take. A token is a UUID in canonical lowercase hyphenated form, one per shot; it becomes the
job's id. A stated seed or token names **one** attempt, so `--retakes` is refused for that shot.
Every fault in the file is named and nothing is rendered (exit 2). Only stated seeds are
limited: an unstated `--seed` of 2**32 or more is the same take as its low 32 bits, under
another digest.

### See the request without sending it: `--compile-only`

```bash
python -m music_video_maker.spokenrender my_script.toml --lines lines/ --out check/ \
    --h3-authorization license/minimax_h3_authorization.pdf --compile-only
```

It loads, lints, plans, pads each line and builds each shot's request, then writes
`check/requests/<shot id>.json` and prints `compiled: <path>`. It also writes the padded lines
under `check/lines/`. It uploads nothing, submits
nothing, opens no socket and asks the server nothing; a file is named in the graph by
`sha256:<its checksum>`. Each request holds the prompt, size, frames, seed, every file in the
order sent (role, path, checksum, size, name) and the graph, plus:

- `prompt_parts`: `[source, text]` pairs that join to exactly `prompt`. `"script"` is your words;
  `"renderer"` is every sentence and separator this package added (the stay-silent sentence, the
  framing sentence, the speaker tag), so a program that checks every word knows which it did not
  write, e.g. `["renderer", " <Picture 1> is the person speaking, and <Audio 1> is their voice."]`.
  The framing sentence is the renderer's, and holds the cast's names from your script.
- `audio`, for a shot with a line: how long the line was, the tail the script added, what it was
  padded to, and how long the shot's frames are, e.g. `"source_seconds": "31/6"`,
  `"tail_seconds": 0.5`, `"frames_seconds": "47/8"`. A line of 124 frames becomes 141.
- `digest`: SHA-256 over the prompt, size, frames, seed, whether anchored, each file's role and
  checksum in order, and the graph with each file named by its checksum. What the server calls
  the files and the token are left out, so a compile and the real last step give the same digest
  if and only if nothing changed between them.
- `digest_without_seed`: the same, leaving out the seed and the name the output is saved under,
  so two attempts at one request (two seeds, or two shot ids) share it and differ in `digest`.

Write it to a different `--out` from the real run, or it replaces that run's request files.

`requests/<shot id>.json` holds the **last** attempt compiled for a shot. After a retake that
kept an earlier take, or a gate that refused a retake, it is not that take's request: what
belongs to a take is `request_digest` in its `provenance.json` notes.

### Stop at the last step: `--gate`

```bash
... --gate "python check_request.py --strict"
```

Before every submission (each retake too), after the uploads and after the graph is built, the
request is written to `out/requests/<shot id>.json` and the program is run, without a shell, with
that path as its last argument, its standard input closed, and a time limit
(`--gate-timeout SECONDS`, default 120). Exit 0 submits exactly the graph written. **The exit
code is the answer:** a gate that prints a refusal and exits 0 lets the job go. Any other exit,
a gate killed by a signal, one that runs out of time, or a program that cannot run submits
nothing for this shot or any after it: the run prints
`refused: <shot id>: <the program's last line>`, frees the card, writes no cut and exits 3. Shots
already rendered keep their takes and records.

### Exit codes

| Code | Meaning |
|---|---|
| 0 | Rendered (or compiled); every compared shot opens on its still |
| 1 | Rendered, with a setup mismatch. An unexpected crash also exits 1, with a traceback |
| 2 | Refused before rendering |
| 3 | A shot was refused and it and everything after it were not submitted: by `--gate`, because its token is already in use or could not be looked up, or because a file changed as it was uploaded |
| 4 | A job with a token was sent and its result was not collected (a lost reply whose lookup failed, found nothing or found two jobs under one token; a lost socket; an output that could not be fetched; a failed render): `unresolved: <shot id> (token <token>): ...` |

### A lost reply

The job's id normally arrives only in the reply to the submission. With a token, the server is
asked before anything is posted (a token already in use is refused), and a lost reply is
recoverable: the client looks the job up by it, and if that does not settle what happened it
stops (exit 4) and sends nothing again. Look later with

```bash
python -m music_video_maker.joblookup 3f2b8c1e-9a4d-4c7e-b1a2-6d5e4f3a2b1c
```

"Not found" does not mean gone: the submission may still be on its way to a queue that looks
empty. Without a token nothing names the job, and a lost reply is an ordinary failure.

## Staging a piece with one person in it

**A person who is small in the frame cannot be given a speaking mouth.** A wide shot of a seated
speaker rendered the mouth as smeared motion, while the same speaker's close shots were clean.
Make the wide shot silent, and let the person speak only where the face is large (about 200 px
of 480 tall, as above).

**A beat with a cause and a reaction is one take.** Someone startled by an off-screen sound who
then collects themselves holds together when one generation does it; assembled from two takes,
the person's manner changes at the cut for no reason. Put the whole beat in one shot's `text`,
then place the sound in the edit against the frame where the movement happens (the frame of
greatest change in the region of the person is a serviceable measure).

**To keep the same room across takes, start the next take from a frame of an earlier one.** An
unanchored render invents a new room every time, so take the frame and use it as the setup's
`still`.

**When a line is too long for one shot, cut at a pause and give the second half a second
setup:** the same still cropped tighter. The join then reads as a move to a closer camera, not
as a jump on one angle. `linesplit` (above) makes the cut in the audio.

## What is not checked (open)

- **Whether a rendered cast image is period-correct.** Needs a vision check on the
  portraits; today it is a person looking.
- **Which engine speaks the lines, and whether the voices differ enough.** A voice
  cloned from the video model's own audio gave every character the same voice; use a
  separate synthesis stage with a distinct voice per character and audition it before
  authoring against it.
- **Whether the delivery is funny.** Only a listener can say.
- **Lip-sync of the finished video.** Check by eye and ear; the repo's lip-sync lessons
  (join placement, leading offset) apply unchanged to a spoken master.
- **The camera still moves inside a shot.** The setup's framing sentence stopped it pulling
  back from a speaker; pans and push-ins remain (same place, new framing by the cut-away).
  `setupmatch` checks the first frame only, because at the cut-away frame no threshold
  separates reframed from relocated. A style line that says "handheld" invites it.
- **The still's face size and wardrobe.** Nothing measures the speaker's face on a still yet
  (crop to roughly 200 px of 480 tall, as above), and a still copies whatever it shows into
  every shot on its setup, a wrong garment included. Fix the still once, and every shot on
  it is fixed.
- **Consecutive shots on one setup.** Restarting both from the same still repeats the pose
  across the cut, which #118 found reads as a jump; chaining the second from the first's
  last frame is the obvious alternative and is untried for speech.
