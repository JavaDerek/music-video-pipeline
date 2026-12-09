"""Alignment quality checks (issue #35): a pure-function evaluator over an
:class:`~music_video_maker.contracts.AlignmentResult`, plus the small amount
of plumbing that turns its findings into log lines and, optionally, a refusal.

Forced alignment can fail badly while reporting nothing: zero-length
segments, five words crammed into 70ms, a single lyric line split across a
38-second gap, or a lyric placed in a passage with no singing in it at all.
None of that raises an exception -- it produces a plausible-looking
:class:`AlignmentResult` that downstream stages happily slice and render.
This module makes those failure modes visible and, on request, blocking.

Public API
----------
- :func:`evaluate_alignment_quality` -- the pure check. No audio, no model,
  no I/O; takes an ``AlignmentResult`` (plus an optional side-channel of
  :class:`LowConfidenceWord` -- see "Per-word confidence" below) and returns
  an :class:`AlignmentQualityReport`.
- :class:`AlignmentQualityReport` / :class:`Finding` / :class:`Severity` --
  the structured result. Each finding names the segment index, its timings,
  and what is wrong, and carries a :class:`Severity` so a caller can
  threshold.
- :func:`format_summary` -- one-line human-readable summary of a report.
- :func:`log_report` -- logs that summary at INFO (always -- this is what
  satisfies "render.log contains an alignment-quality summary on every
  run"), plus one WARNING/ERROR line per finding at its severity.
- :func:`raise_if_blocking` -- the "optionally refuse" half. A no-op unless
  ``strict=True`` *and* the report has a finding at/above ``threshold``
  (default :attr:`Severity.CRITICAL`), in which case it raises
  :class:`AlignmentQualityError` carrying the report. This is a typed
  exception, not a bare bool, specifically so a caller several layers up
  (cli.py) can catch it, log the report it carries, and choose its own exit
  code -- this module never calls ``sys.exit`` itself.

Wiring convention for callers (e.g. cli.py, which owns exit-code decisions
and is not touched by this module): call ``evaluate_alignment_quality(result)``
after alignment, then ``raise_if_blocking(report, strict=cfg.strict_alignment)``.
``music_video_maker.alignment.align()`` already does exactly this internally
on every call (logging the summary unconditionally, and raising only when
its own ``strict_alignment=`` argument is ``True``), so most callers never
need to call this module directly at all.

Per-word confidence (issue #35 item 4) -- VERIFIED, not assumed
-----------------------------------------------------------------
Read directly from the installed ``stable_whisper`` package
(``stable_whisper/result.py``'s ``WordTiming.__init__``): each aligned word
carries an ``Optional[float] probability`` attribute, populated by the same
forced-alignment code path ``model.align()`` uses
(``stable_whisper/alignment.py``, e.g. its ``fail_segs`` check reads
``word.probability``). So yes, per-word confidence exists and low
confidence *is* a cheaper, more direct signal than the timing heuristics
below for the "hallucinated word" case -- a word forced onto a time span
where the model finds no matching audio typically has near-zero
probability. But that field lives on stable-ts's own result objects, not on
this project's ``contracts.WordTiming`` (which this module does not own and
must not change) -- so there is nowhere on ``AlignmentResult`` to carry it
through. Instead, ``alignment.align()`` extracts it from the raw stable-ts
result *before* conversion and passes it into
``evaluate_alignment_quality(..., low_confidence_words=...)`` as a bag of
:class:`LowConfidenceWord`. The probability field is optional on stable-ts's
own object (``Optional[float]``) -- treated defensively here: a word with no
probability is silently skipped, never treated as automatically bad.

Counterpoint (issue #33 level 3)
--------------------------------
When the result carries concurrent segments (a
``alignment.CounterpointAlignmentResult``), they are evaluated too -- but
separately from the spine and never against it. Two reasons, both structural:

- A concurrent segment **overlaps the spine by definition**. Running the
  pairwise order/overlap checks across the two tuples would report the
  feature as a defect, once per segment.
- A concurrent segment's timings are **derived** (distributed proportionally
  across the spine's span), not measured against audio. So its findings are
  capped at WARNING and use their own codes: the honest signal they carry is
  about the *lyrics file* ("more counterpoint words than the spine span can
  hold"), not about the aligner, and ``--strict-alignment`` must not refuse a
  render over arithmetic this module did itself.

``segment_count`` stays the spine count -- that is the timeline the video is
cut against -- with the concurrent count reported alongside it in
``counterpoint_segment_count`` and in :func:`format_summary`.

Thresholds
----------
Every threshold below is a named module constant with a comment justifying
the number, and every one is overridable as a keyword argument to
:func:`evaluate_alignment_quality`. None of them are wired into
``config.py`` -- that file is not owned by this module.

Known heuristic limitations (documented, not hidden)
------------------------------------------------------
``split_lyric_line`` and ``isolated_segment`` cannot see the original
per-line lyric boundaries (``AlignedSegment`` does not carry one) or VAD
silence maps (not exposed on the contract either), so both rely on
timing + text heuristics that are necessarily imperfect:

- ``split_lyric_line`` flags a large gap only when the earlier segment's
  last word is a closed-class word that rarely ends a clause (a contracted
  subject, article, preposition, conjunction, ...). A genuine two-line gap
  that happens to end on one of those words will occasionally be
  over-flagged; that is judged a much smaller cost than staying silent on
  the 38-second split this issue exists to catch.
- ``isolated_segment`` deliberately does **not** evaluate the *first*
  segment in a result -- a long instrumental intro before the first vocal
  is completely normal and must never be flagged. The *last* segment is
  evaluated asymmetrically (a large gap-before alone is enough, since there
  is no "after" neighbor to compare against) because the real-world
  hallucination this issue documents is itself the last aligned segment,
  arriving long after the true vocal ended. This trades a small false-positive
  risk (a legitimately late final line after a long bridge) for catching the
  documented failure; there is no fixture in this project requiring the
  trailing edge to be false-positive-free, so this trade was made
  deliberately.

Voice-in-unplaced-gap check (issue #80)
----------------------------------------
Issue #71 asks, of every *placed* segment, "is there a voice where you put
this lyric". Issue #80 is its mirror: "is there a voice where you placed
NOTHING". A span the aligner skipped is invisible to every check in this
module, including #71's, because none of them examine anything but placed
segments -- an omission leaves no record for a check to attach to. This is
what let a viewer catch "he is back on non-snowy tower, with singing
playing, but he isn't singing" at 4:55 of a real render when nothing in the
quality report had.

The check (a no-op unless ``audio_path`` is given, same exception as #71's):
reuse the same decoded-once master and the same per-segment consonant-band
shares #71 already computes; enumerate the spans no placed segment covers
(including the trailing span after the last segment -- deliberately, since a
silent tail is the trap this check must resist firing on, not a case to
special-case away); tile each qualifying gap into equal windows; gate out
any window whose full-band level sits far below the placed segments' own
typical level (GAP_LEVEL_DROP_DB), because a share ratio computed from two
near-silent measurements is meaningless in either direction; and compare the
loudest surviving window's share against the same median baseline #71 uses.

**Honesty requirement, non-negotiable:** #71's LOW-ratio flag is unambiguous
-- a tonal fadeout genuinely has no energy above the consonant band. This
check's HIGH-ratio flag is not: cymbals, hi-hat and a bright lead guitar all
live above 3.4kHz too, so a high ratio is a candidate worth a human ear, not
proof of a voice. It is a WARNING for exactly this reason, never CRITICAL,
and ``--strict-alignment`` never refuses on it alone. See
GAP_VOCAL_ENERGY_RATIO_THRESHOLD's docstring for the calibration (3 of 13
real gaps fire, one adjudicated true positive ranked first, two recorded as
unadjudicated rather than false positives) and for why this is also the
check that tells an operator their ``alignment_model_size`` is too small for
the song (issue #80's own point, and #42's).

Voiced-periodicity check (issue #96)
-------------------------------------
#71 measures **brightness** -- the share of a window's energy above 3.4kHz --
and calls a lyric phantom when there is almost none. That works on a tonal
fadeout and fails on a guitar note, because a plucked string's harmonics live
in the same band. FINDINGS F43 measured both halves of that failure on
"Deathless": ``'mushrooms grow.'`` (228.590-230.150s, a guitar note with the
word "So" at the very end) is not even in the bottom 10 of 57 placed segments,
and ``'you.'`` (378.470-379.430s, instrumental) has the *lowest* share on the
whole track and still did not clear #71's threshold. Lowering the threshold
would catch the second and still miss the first: a consonant-band share
cannot tell a fricative from a plucked string.

So this check asks a different question -- **is the sound here periodic?** --
using :mod:`music_video_maker.voicing`, a pure-stdlib NCCF voicing detector
run over the same single mono-16kHz decode #71 and #80 already make. Same
shape as both of them: self-calibrated against this track's own median (#71),
level-gated so a ratio is never computed from two near-silent measurements
(#80), and degrading to "skip, with a logged reason" on every failure.

It is a **WARNING**, never CRITICAL, and ``--strict-alignment`` never refuses
on it, for two reasons stated here rather than buried: its threshold has not
been calibrated against a real master (see VOICING_RATIO_THRESHOLD), and the
measurement genuinely cannot separate a sung vowel from a sustained pitched
instrument -- see :mod:`music_video_maker.voicing`'s "What this CANNOT
distinguish". The two statistics that might (``f0_jitter_pct`` and
``f0_span_semitones``) are reported in every finding and in the calibration
table, and are deliberately **not** thresholded: this project has shipped a
lint scored on a partial corpus twice (#60, #76) and retired it both times.

Calibrate it before trusting the number, in one CPU command on the machine
that holds the master::

    python -m music_video_maker.calibrate_voicing --config run_v13.toml

-- see :mod:`music_video_maker.calibrate_voicing` and
``docs/voicing-corpus.md`` for what to look at in its output.

The transcript as a second witness (issue #105, part 2)
--------------------------------------------------------
Every check above assumes the lyrics file is right and asks whether the
aligner placed it well. Given a transcript of the isolated vocal stem
(``draft_lyrics``' ``*.words.json``, via ``transcript_file``), three more are
possible; :mod:`music_video_maker.transcript_witness` makes the comparison and
says why it is built the way it is. ``transcript_disagreement``: a segment
placed far from where its words were heard, or -- for a line too short to
match -- outside the heard span its neighbours allow. ``transcript_sung_not_written``
and ``transcript_written_not_sung``: the lyrics file disagreeing with the
singing. All WARNING: the transcript checks and reports, and never moves a
timestamp. Measured against #42 and #71's documented misplacements, every one
fires; see that module for what it cannot see.
"""

from __future__ import annotations

import logging
import re
import shutil
import statistics
import subprocess
import tempfile
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path

from music_video_maker import transcript_witness, voicing
from music_video_maker.contracts import (
    AlignedSegment,
    AlignmentResult,
    AudioChunk,
    TimingUnverified,
)

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Thresholds -- named constants, each justified, each overridable.
# --------------------------------------------------------------------------- #

# A segment shorter than this cannot contain a real spoken/sung syllable --
# the shortest phonemes run roughly 30-50ms. Exact 0.0s ("zero-length")
# segments are the clearest case (e.g. this issue's 198.580 -> 198.580
# "I'm"); this constant also catches near-zero ones without being so large
# it swallows the genuinely-short-but-real 70ms/5-word segment below (that
# one is caught by the words-per-second check instead).
NEAR_ZERO_DURATION_S = 0.03

# Fastest plausible sung/spoken delivery. Sustained fast rap can reach
# ~5-6 words/sec; auctioneer-fast speech tops out near 7-8. Set comfortably
# above real fast delivery but two orders of magnitude below the observed
# failure (5 words / 70ms = ~71 words/sec).
MAX_WORDS_PER_SECOND = 7.0

# Slowest plausible sustained delivery. Ballad-paced held notes can run a
# couple of seconds per word -- this project's own "normal song" fixture
# has a segment at ~0.62 words/sec. Below this it is more likely a
# stretched/misaligned span than a real held note.
MIN_WORDS_PER_SECOND = 0.2

# A pause *within* one lyric line rarely exceeds a few seconds of phrasing.
# 8s is generous headroom above ordinary in-line breathing pauses, while
# staying far below both a legitimate between-line/section gap (this
# project's own "long gap" fixture uses 30s) and the ~38s split-line
# failure this issue documents.
INTRA_LINE_GAP_S = 8.0

# How large a gap-before (see the "isolated_segment" docstring note above
# for why this is asymmetric, non-first/last-segment-only) has to be before
# a segment is treated as disconnected from the vocal activity around it --
# the fingerprint of a hallucinated lyric placed into an instrumental
# passage. Set well above ordinary between-line gaps and below the ~37s
# gap observed in the real failure.
ISOLATED_SEGMENT_GAP_S = 20.0

# stable-ts's own forced-alignment token probability (see the "Per-word
# confidence" docstring section). Below LOW, the aligner had weak evidence
# for the placement; below CRITICAL, essentially none.
LOW_WORD_CONFIDENCE = 0.35
CRITICAL_WORD_CONFIDENCE = 0.10

TIMING_UNVERIFIED_SHARE = 0.5
"""Issue #104 (a): a sung chunk is marked *timing unverified* when at least this
share of its words score under :data:`LOW_WORD_CONFIDENCE`.

Why a share and not "any low word": on the "Deathless" v16 re-alignment 42% of
all 254 words score under 0.35 and 28% under 0.10, so a single low word flags 33
of the 38 sung chunks and tells the operator nothing. A share of one third
flags 20, a majority 14, two thirds 7. A majority includes chunk 63
(438.83-446.83 s, 4 of 7 words low), the viewer's reported desync -- and is
still more than a third of the song, which the log says: the signal is "listen
to these first", not "these are wrong". One song, one model size (small), one
known-bad chunk: the config key ``timing_unverified_share`` exists so a second
song can move it. Chunk 63 at 4/7 (0.57) sits close to the line, so this is a
default to revisit, not a measured optimum."""

MIN_WORDS_FOR_COLLAPSE_CHECK = 20
"""Below this many words the whole-track fraction is noise, and the caller may
have supplied only the words it already suspected."""

TRACK_CONFIDENCE_COLLAPSE_FRACTION = 0.60
"""Share of the track's words below ``critical_word_confidence`` at which the
alignment stops being trustworthy *as a whole*.

Calibrated against a real measurement rather than taste: the corrected "Lucky
Ones" transcript -- a usable alignment with four genuine, locatable defects --
came in at 24% below 0.10. A threshold under that would condemn a workable
track; 60% says most of the song had essentially no acoustic support, which is
the signature of the wrong audio, the wrong lyrics, or the wrong language."""

# Closed-class function words that virtually never end a grammatical
# clause/sentence in English lyrics: contracted subjects, articles,
# prepositions, conjunctions. A segment ending in one of these, paired with
# a large gap to the next segment, is treated as *the same lyric line*
# continuing after a mis-timed jump rather than a legitimate pause between
# two distinct lines. Heuristic and necessarily imperfect -- see the module
# docstring's "Known heuristic limitations" section.
CLAUSE_CONTINUATION_WORDS = frozenset(
    {
        "i'm", "we're", "you're", "they're", "he's", "she's", "it's", "that's",
        "there's", "who's", "i", "we", "you", "he", "she", "they", "the", "a",
        "an", "and", "but", "or", "so", "because", "if", "when", "while", "to",
        "of", "in", "on", "at", "for", "with", "by", "my", "your", "his", "her",
        "our", "their", "its", "is", "are", "am", "was", "were", "be", "been",
    }
)

# The consonant band (issue #71): d/th/l/s/F/v/m/r and most of the rest of
# English consonant articulation put energy above this frequency; a tonal
# instrumental fadeout does not. See the "Vocal-energy check" docstring
# section below and VOCAL_ENERGY_RATIO_THRESHOLD's comment for the
# measurement this number and the threshold below it are based on.
CONSONANT_BAND_HZ = 3400.0

# Below this duration, a highpass-filtered RMS estimate is averaging over too
# few cycles to be trustworthy in either direction -- too short to safely
# treat as a real measurement of "no voice here" (a false CRITICAL) or to
# let it distort another segment's baseline (a false negative on that other
# segment). Every real segment measured for this issue (all >=1.28s, see the
# docstring) cleared this easily; the ~70ms 5-word pileup this module's own
# words-per-second check exists to catch would not, and is correctly left to
# that check instead.
MIN_SEGMENT_DURATION_FOR_VOCAL_ENERGY_S = 1.0

# A baseline built from fewer than this many other qualifying segments is a
# guess, not a measurement -- same reasoning as MIN_WORDS_FOR_COLLAPSE_CHECK
# above. Below this, the check is skipped for that segment entirely rather
# than compared against noise.
VOCAL_ENERGY_BASELINE_MIN_SEGMENTS = 3

VOCAL_ENERGY_RATIO_THRESHOLD = 0.10
"""How small a segment's consonant-band share can be, relative to the
*median* share across this track's other qualifying placed segments, before
it is flagged as having no vocal energy at all.

Median rather than mean or max: a track where many placed segments are
themselves hallucinated (the scenario this constant's docstring is required
to address) drags a mean down with them and lets a single loud "other"
segment set an unstably high ceiling for max: the number needs to still mean
something with a *minority* of the "other" segments contaminated, which is
what a median gives for free -- see
test_finding_still_fires_when_two_of_five_other_segments_are_also_phantom.

Calibrated 2026-08-15 against real masters decoded to mono 16kHz (matching
what this module actually does -- see _decode_to_mono_16khz), consonant band
>3.4kHz, share = highpass RMS power / total RMS power over each window:

  "Deathless" (issue #71's case), ratio against the median of 23 other real
  sung windows (0.0026-0.0460, median 0.0157):
    - quietest REAL vocal window measured, 386-391s ("Now the island is no
      longer..."): share 0.0026 -> ratio 0.166 (16.6% of baseline)
    - second-quietest real window, 54-62s: share 0.0057 -> ratio 0.287 (29%)
    - the phantom itself, "deathless, Forevermore!" `small` placed at
      495-502s, 12s into the fadeout: share 0.0009 -> ratio 0.057 (5.7%)
    - the same phantom's tighter 498.73-501.63s span: share 0.0003 ->
      ratio 0.019 (1.9%)

  "The Lucky Ones" (issue #42's case, already caught by isolated_segment's
  51s/37s gap -- this check is not required to also catch it, and on the
  measurement below it does not): ratio against the median of 21 other real
  sung windows (0.0164-0.0855, median 0.0267):
    - quietest real window: share 0.0164 -> ratio 0.614 (61%)
    - the "the lucky one." phantom at 235.68-238.56s: share 0.0135 ->
      ratio 0.506 (51%) -- NOT caught by this check. Unlike "Deathless"'s
      fadeout, this window sits inside a still-playing instrumental outro
      (percussion has its own energy above 3.4kHz), so silence-vs-voice
      is not this track's phantom's acoustic signature the way it is on
      "Deathless"; the gap heuristic is what catches it, and it does.

0.10 sits between the worst-measured phantom ratio (5.7%) and the
lowest-measured real ratio (16.6%) -- closer to the real floor than the
phantom ceiling, deliberately: a missed phantom costs a viewer-visible
defect after hours of GPU time, a false positive costs one log line (or,
under --strict-alignment, a refusal before any of those hours are spent --
still cheaper than the alternative). 0.15 or higher was rejected: it leaves
under a 2x margin from the 16.6% real floor, which is too little room for a
song whose quietest real line is quieter than "Deathless"'s. 0.05 was
rejected as too conservative given that cost asymmetry -- it would have
missed this issue's own tighter 1.9%-ratio measurement of the documented
failure had the wider chunk-level span (5.7%) not been the one evaluated."""

# Issue #80 -- #71's mirror. #71 asks "is there a voice where you PLACED this
# lyric"; these four constants ask "is there a voice where you placed
# NOTHING". An omitted placement leaves no record for any existing check to
# examine, so a span the aligner skipped entirely was invisible to every
# check above, including #71's -- see the "Voice-in-unplaced-gap check"
# section further down for the algorithm and the honesty requirement this
# check carries (a HIGH consonant-band ratio is not proof of a voice the way
# #71's LOW ratio is proof of its absence).

GAP_MIN_DURATION_S = 4.0
"""How large an unplaced span between (or after) aligned segments has to be
before it is worth measuring at all. Below this, a gap is ordinary word-to-
word or line-to-line breathing space, not a candidate for "the aligner
skipped real singing here." Set equal to GAP_WINDOW_S so the shortest
qualifying gap still produces exactly one full window rather than a
fractional one."""

GAP_WINDOW_S = 4.0
"""Width of the equal-sized tiles a qualifying gap is cut into before
measuring. Matches #71's own placed-segment spans in order of magnitude (its
calibration segments run 1.28s-7.29s) -- narrow enough that a single sung
phrase inside a long instrumental break isn't diluted by averaging across
silence on either side of it (see GAP_VOCAL_ENERGY_RATIO_THRESHOLD's
docstring for the measured cost of skipping this step: whole-gap averaging
was tried and rejected).

This is a *nominal* width, not an exact one, and the difference is worth
stating because nothing else here does: ``_check_unplaced_gaps`` tiles a gap
into ``int(gap_len // GAP_WINDOW_S)`` windows of ``gap_len / window_count``
each, so a window is exactly 4.0s wide only when the gap is an exact multiple
of 4.0s. A 6.0s gap is measured as ONE 6.0s window; in general a window is
somewhere in [4.0s, 8.0s). The dilution this constant exists to defeat is
therefore bounded at 2x rather than removed -- which is a real (small)
residue of the whole-gap-averaging defect, not an oversight. It is left
exactly as it is because GAP_VOCAL_ENERGY_RATIO_THRESHOLD's 2.0 was
calibrated against *this* arithmetic on the real "Deathless" master, so
re-tiling silently invalidates every number in that docstring. Pinned by
``tests/test_alignment_quality.py::
test_a_gap_between_one_and_two_window_widths_is_measured_as_a_single_window``."""

GAP_LEVEL_DROP_DB = 15.0
"""How far below the placed-segment median full-band level (``median_level_db``,
computed the same pass as the baseline share -- see the "Voice-in-unplaced-gap
check" section) a window's own full-band RMS can fall before it is gated out
of consideration, regardless of its consonant-band share.

This is the trap issue #80 names explicitly: consonant-band share is a power
*ratio*, and a ratio of near-nothing to near-nothing is meaningless -- pure
digital-silence-adjacent noise can score a higher share than a real vocal
because both bands are dominated by noise floor rather than signal. #71 never
needed this gate because it only ever flags a LOW ratio, and a quiet-but-real
window and a truly silent one both read as "low" -- the failure mode is
symmetric only in the high direction.

Deathless calibration (2026-08-22, 49 qualifying placed segments): median
full-band RMS -15.74dB, full range -22.31...-14.38dB, so the gate floor lands
at -30.74dB on this track. The real trailing tail, 501.63-512.08s, measures
-67.8dB and every one of its windows is gated out by this floor -- confirming
the gate does its job on the exact case the issue's own proposal called out
(the post-fadeout window that scored 0.0452, higher than several real
vocals, entirely on noise)."""

GAP_VOCAL_ENERGY_RATIO_THRESHOLD = 2.0
"""How far a gap's peak surviving window's consonant-band share has to sit
*above* the placed-segment median (``baseline_share``) before the gap is
flagged as plausibly containing an unplaced voice. This is #71's ratio
mirrored to the other side of 1.0: #71 flags small; this flags large.

Calibrated 2026-08-22 against the real "Deathless" master, 13 gaps
>=GAP_MIN_DURATION_S, peak-window ratios: 1.63, 1.49, 2.75, 1.02, 1.72, 3.51,
2.48, 0.40, 0.90, 1.01, 1.00, 1.21, and the trailing tail (every window
gated out by GAP_LEVEL_DROP_DB before a ratio is even considered).

The one known true positive is 288.65-297.41s -- the viewer's own "4:55 he is
back on non-snowy tower, with singing playing, but he isn't singing" -- and
it is the highest ratio on the track, 3.51, peak window 293.03-297.41s (share
0.0616, level -16.11dB). The other two firings at this threshold,
131.03-137.15s (2.75) and 320.97-378.47s (2.48), are recorded as
*unadjudicated*, not as false positives: the lyric at 131s reads "...for an
endless night" with an ellipsis exactly there (a held/paused vocal is
plausible), and 320.97-378.47s is a 57.5s instrumental break where a real
lead instrument living above 3.4kHz is at least as likely an explanation as a
voice -- this check cannot tell the two apart, and says so in its own
finding message.

Rejected candidates, in the direction cheap-mistake-favoring (CLAUDE.md: "A
guard's threshold belongs near the evidence, on the side whose mistake is
cheap"):
  - 3.0 -- fires on exactly the one labelled positive and nothing else, but
    sits 0.07 below it: zero margin. A threshold tuned to fire on exactly one
    example, with no room to spare, misses any track whose missed vocal is
    marginally quieter than this one. The mistake this threshold guards
    against (a false positive) costs one log line; the mistake it invites (a
    passage rendered mute over real singing) costs hours of GPU and a viewer
    finding it. The cheap mistake is the one to risk.
  - 2.5 -- 0.57 below the positive; excludes 320.97-378.47 only because that
    gap is long enough to dilute a short vocal across many windows, which is
    exactly the dilution GAP_WINDOW_S's tiling exists to defeat -- a
    threshold that relies on dilution to stay quiet is fragile in the wrong
    direction.
  - 1.5 -- pulls in the two longest instrumental breaks on the track (1.72
    and 1.70): it starts firing on the song's ordinary structure rather than
    on a defect.
  - an absolute consonant-band-share threshold with no ratio -- rejected for
    the same reason #71 rejected one: it needs recalibrating per mix, and the
    self-calibrating median is already in hand.
  - whole-gap averaging without windowing -- measured and rejected: it scores
    the true positive at 2.50 (still over 2.0, so it would technically still
    catch it) but the 57.5s break at only 1.09, i.e. it dilutes a short real
    signal spread across a long gap into invisibility -- the general defect
    GAP_WINDOW_S's tiling exists to avoid, not just this track's specific
    numbers.

2.0 sits below the true positive (3.51) with real margin (a low-side move to
2.5 still catches it) while staying above the song's ordinary instrumental
structure (1.72, the highest non-firing ratio measured). Honesty requirement,
restated because it is non-negotiable: a HIGH consonant-band ratio is *not*
specific to a voice the way a LOW one is specific to its absence -- cymbals,
hi-hat and a bright lead guitar all live above 3.4kHz. This fires on 3 of 13
gaps on the calibration track, with exactly one adjudicated true positive
ranked first; its job is to rank candidates and name a window for a human to
listen to, never to assert a voice is there. It is a WARNING for exactly this
reason and --strict-alignment never refuses on it. A track that fires here
often is also the signal that alignment_model_size is too small for the song
(issue #80's own point, and #42's) -- today that is otherwise only
discoverable by ear."""

# Issue #96 -- the voiced-vs-unvoiced axis #71's consonant-band share is blind
# to. See the module docstring's "Voiced-periodicity check" section for the
# measured failure these four constants exist to answer, and
# music_video_maker/voicing.py for what the measurement can and cannot
# distinguish.

VOICING_FRAME_LEVEL_DROP_DB = 20.0
"""How far below the track's median placed-segment RMS one 32ms analysis
frame's own RMS may fall before it is dropped from the voiced-fraction
statistic entirely -- from the numerator *and* the denominator.

This is #80's gate applied one level down, and it is what makes the statistic
mean "of what is audible in this span, how much is periodic" rather than "how
much of this span is loud". Without it a segment whose span happens to
include a breath or a beat of silence at either edge reads as part-unvoiced
for a reason that has nothing to do with the aligner, and a phantom placed
over pure silence reads as a periodicity failure when it is really #71's
level failure -- two checks reporting one defect, with the noisier one
arriving first.

20dB rather than #80's 15dB because this gate applies to a single short frame
inside a span, not to a 4s window: syllable-level dynamics inside one sung
phrase are wider than the difference between two phrases. Not calibrated
against a real master -- see VOICING_RATIO_THRESHOLD, which says what to run
and what to look at."""

VOICING_MIN_MEASURED_FRAMES = 10
"""Frames that must survive VOICING_FRAME_LEVEL_DROP_DB before a span is
judged at all -- 10 frames is 200ms at ``voicing.HOP_S``.

Below this the span is recorded as **unmeasured**, not as unvoiced. That is
#93's rule in this module: a zero from a detector is not evidence of absence
unless something asked the second question, and a span whose every frame was
gated out has told us about its level, not about its voice. #71 is the check
that owns the level question and it has already run on the same span."""

SUSTAINED_TONE_HNR_DB = 10.0
"""How harmonic a placed segment may be before it is reported as more likely
a sustained pitched instrument than a voice.

**Calibrated against the real master on 2026-10-04** (issue #96), which is
what :data:`VOICING_RATIO_THRESHOLD` below still lacks. Ranking all 49 judged
placed segments of "Deathless" by HNR:

  ====== ======== ==================================================
  rank   HNR dB   what it is
  ====== ======== ==================================================
  1      21.9     ``'deathless, Forevermore!'`` 498.730 -- over silence
  2      12.5     ``'mushrooms grow.'`` 228.590 -- over a guitar note
  3      7.5      ``'past Volokov's mill,'`` -- the most harmonic SUNG line
  ...    <=7.5    the other 46 sung segments
  ====== ======== ==================================================

Both phantoms are the top two of 49 and nothing sung comes near them, so this
threshold sits in the empty 7.5-12.5 dB band, at its midpoint. The direction
is the finding: **a phantom is too clean, not too quiet.** A voice carries
breath, onset noise and vibrato; a plucked string and a pure tone do not, so
the segment that reads *most* like a textbook voice is the one that is not one.

Two limits, both measured rather than assumed:

  - It is a restatement of ``median_nccf`` (Boersma's relation), not
    independent evidence. Thresholding HNR and thresholding median NCCF are
    the same act; HNR is used because the issue names it and because decibels
    have a band a human can reason about.
  - It does **not** catch the third F43 phantom, and no movement of this
    number would. ``'you.'`` 378.470-379.430 measures **2.2dB** HNR at
    -23.8dBFS -- squarely inside the sung range, because an instrumental bed
    is not a clean single tone. That one is the *quiet* case and #71's axis
    owns it. A threshold here must not be sold as covering all three.

Re-derive with ``python -m music_video_maker.calibrate_voicing --config
<run>.toml`` and read the ``hnr_dB`` column against the sung segments of that
track, as above."""

VOICING_RATIO_THRESHOLD = 0.30
"""How small a placed segment's voiced fraction may be, relative to the
*median* voiced fraction across this track's other measurable placed
segments, before it is reported as having no voice in it.

**Calibrated 2026-10-04, and it flags nothing.** Over "Deathless"'s 49 judged
placed segments this statistic fires on **0** of them, and both known phantoms
score at its *ceiling* (voiced fraction 1.00): a plucked string and a sustained
tone are more periodic than a sung vowel, so the fraction ranks a phantom as
the most voiced material in the song. The axis that does separate them is
harmonic-to-noise ratio -- see :data:`SUSTAINED_TONE_HNR_DB`, which is the
finding that came out of that calibration. This threshold is kept because the
opposite failure is real too (a lyric placed over broadband noise or a
non-pitched bed scores low here and nothing else would catch it), but it has
never fired on real material and should not be read as the phantom check.
What is reasoned rather than measured:

  - The statistic is a ratio against the track's own median, so it inherits
    #71's self-calibration and needs no absolute level to mean anything --
    a track mixed brighter or duller moves its own baseline with it.
  - A real sung segment interleaves vowels with consonants and breaths, so
    its voiced fraction is well under 1.0 even when nothing is wrong; the
    median across a song's placed segments is the honest denominator.
  - 0.30 is chosen on the same cost asymmetry #71 records: a missed phantom
    costs a viewer-visible defect after hours of GPU, a false positive costs
    one WARNING line. It is a *looser* fraction than #71's 0.10 because the
    underlying statistic is bounded in [0, 1] and already gated, so there is
    less headroom below the real floor to give away.

The synthetic probe this was built against (see ``tests/test_voicing.py``,
and ``docs/voicing-corpus.md``): a harmonic voice with vibrato scores a
voiced fraction of 1.00, broadband noise 0.00, near-silence is gated out
entirely -- and a decaying plucked string also scores 1.00, which is the
documented limit of the whole approach rather than a threshold problem.

That calibration, run on the machine that holds the master::

    python -m music_video_maker.calibrate_voicing --config run_v14_cine.toml \
        --window 228.590-230.150 --window 378.470-379.430 --window 498.730-501.630

reported ``vf_ratio`` 1.50 (the ceiling) for both judged phantoms and flagged
none of the 49. ``jitter%`` was checked as the module's own next suggestion and
does **not** separate either: the phantoms sit at 0.10-0.12% and three sung
segments sit at or below that. ``hnr_dB`` separates with a clean 5dB gap, which
is where :data:`SUSTAINED_TONE_HNR_DB` came from."""

# --------------------------------------------------------------------------- #
# Finding codes.
# --------------------------------------------------------------------------- #

FINDING_ZERO_LENGTH = "zero_length_segment"
FINDING_NEGATIVE_DURATION = "negative_duration_segment"
FINDING_WPS_HIGH = "implausible_words_per_second_high"
FINDING_WPS_LOW = "implausible_words_per_second_low"
FINDING_OUT_OF_ORDER = "out_of_order_segment"
FINDING_OVERLAP = "overlapping_segments"
FINDING_SPLIT_LINE = "split_lyric_line"
FINDING_ISOLATED = "isolated_segment"
FINDING_LOW_CONFIDENCE = "low_word_confidence"
FINDING_CONFIDENCE_COLLAPSE = "track_confidence_collapse"
FINDING_COUNTERPOINT_RATE = "counterpoint_delivery_rate"
FINDING_COUNTERPOINT_SPAN = "counterpoint_degenerate_span"
FINDING_NO_VOCAL_ENERGY = "no_vocal_energy_in_placed_segment"
FINDING_VOICE_IN_UNPLACED_GAP = "voice_in_unplaced_gap"
FINDING_CRAMMED_BEFORE_BREAK = "line_crammed_before_long_break"
FINDING_HELD_WORD_ORPHANED = "held_word_orphaned_after_silence"
FINDING_NO_VOICED_PERIODICITY = "no_voiced_periodicity_in_placed_segment"
FINDING_SUSTAINED_TONE = "sustained_tone_under_placed_segment"

PHANTOM_SUSPECT_CODES = frozenset(
    {
        FINDING_NO_VOCAL_ENERGY,
        FINDING_NO_VOICED_PERIODICITY,
        FINDING_SUSTAINED_TONE,
        FINDING_ISOLATED,
    }
)
"""Finding codes that mean "there may be no voice where this lyric was placed".

Consumed by :func:`suspect_segment_indices`, which is how a *downstream* stage
gets to know that a segment it is about to reason about is doubted -- see
``slicing.slice_audio``'s ``suspect_segment_indices`` (issue #92: the merge
detector reads the aligner's segments as ground truth, so it inherits every
phantom #96 describes).

``FINDING_ISOLATED`` is in the set because it is the check that caught #42's
"The Lucky Ones" phantom, which neither acoustic check does; the two acoustic
ones are #71 (no energy above the consonant band) and #96 (no periodicity).
Notably absent: ``FINDING_LOW_CONFIDENCE``. Forced alignment places a word
whether or not the acoustic model is confident, 24% of a *good* track's words
scored under 0.10 (see :func:`_check_low_confidence_words`), and a set this
broad would mark most of a real song suspect and tell a downstream consumer
nothing."""


class Severity(IntEnum):
    """Ordered so ``severity >= Severity.WARNING`` etc. works directly."""

    INFO = 0
    WARNING = 1
    CRITICAL = 2


@dataclass(frozen=True)
class LowConfidenceWord:
    """One word from the raw stable-ts result whose alignment ``probability``
    fell below a confidence threshold. Built by ``alignment.align()`` from
    the raw stable-ts result (which carries ``.probability``; see the module
    docstring) -- this module never touches stable-ts or ``contracts.py``
    directly."""

    segment_index: int
    word: str
    start: float
    end: float
    probability: float


@dataclass(frozen=True)
class Finding:
    """One quality issue. ``segment_index`` is the primary segment the
    finding is about; ``related_segment_index`` is set for pairwise checks
    (e.g. a gap finding names both the segment before and after the gap)."""

    segment_index: int | None
    start: float
    end: float
    severity: Severity
    code: str
    message: str
    related_segment_index: int | None = None


@dataclass(frozen=True)
class AlignmentQualityReport:
    """The full result of :func:`evaluate_alignment_quality`."""

    findings: tuple[Finding, ...] = field(default_factory=tuple)
    segment_count: int = 0
    """Spine segments -- the timeline. Counterpoint is counted separately."""
    counterpoint_segment_count: int = 0
    """Concurrent segments evaluated (issue #33). ``0`` for every level-1 and
    level-2 file, which is every file written before counterpoint existed."""
    word_confidences: tuple[LowConfidenceWord, ...] = ()
    """Every word the caller supplied, with its probability (issue #104 (a)).
    ``alignment.align`` supplies all of the track's words, which is what lets
    :func:`timing_unverified_chunks` compute a per-chunk *share*; a caller that
    passed only suspected words gets a share over those words only."""

    @property
    def is_clean(self) -> bool:
        return not self.findings

    @property
    def max_severity(self) -> Severity | None:
        return max((f.severity for f in self.findings), default=None)

    def at_least(self, severity: Severity) -> tuple[Finding, ...]:
        """Findings at or above ``severity``."""
        return tuple(f for f in self.findings if f.severity >= severity)

    def counts_by_severity(self) -> dict[Severity, int]:
        counts = dict.fromkeys(Severity, 0)
        for finding in self.findings:
            counts[finding.severity] += 1
        return counts


class AlignmentQualityError(RuntimeError):
    """Raised by :func:`raise_if_blocking` when strict mode is on and the
    report has a finding at/above the blocking severity threshold. Carries
    the full report so a caller several layers up (cli.py) can log/print
    details before choosing how to exit -- this module never exits the
    process itself."""

    def __init__(self, report: AlignmentQualityReport, *, threshold: Severity) -> None:
        self.report = report
        self.threshold = threshold
        blocking = report.at_least(threshold)
        super().__init__(
            f"Alignment quality check failed: {len(blocking)} finding(s) at or above "
            f"{threshold.name} severity (of {len(report.findings)} total across "
            f"{report.segment_count} segment(s))"
        )


# --------------------------------------------------------------------------- #
# The pure evaluator.
# --------------------------------------------------------------------------- #


def evaluate_alignment_quality(
    result: AlignmentResult,
    *,
    low_confidence_words: Sequence[LowConfidenceWord] = (),
    near_zero_duration_s: float = NEAR_ZERO_DURATION_S,
    max_words_per_second: float = MAX_WORDS_PER_SECOND,
    min_words_per_second: float = MIN_WORDS_PER_SECOND,
    intra_line_gap_s: float = INTRA_LINE_GAP_S,
    isolated_segment_gap_s: float = ISOLATED_SEGMENT_GAP_S,
    low_word_confidence: float = LOW_WORD_CONFIDENCE,
    critical_word_confidence: float = CRITICAL_WORD_CONFIDENCE,
    track_confidence_collapse_fraction: float = TRACK_CONFIDENCE_COLLAPSE_FRACTION,
    audio_path: str | Path | None = None,
    consonant_band_hz: float = CONSONANT_BAND_HZ,
    vocal_energy_ratio_threshold: float = VOCAL_ENERGY_RATIO_THRESHOLD,
    vocal_energy_min_duration_s: float = MIN_SEGMENT_DURATION_FOR_VOCAL_ENERGY_S,
    vocal_energy_min_baseline_segments: int = VOCAL_ENERGY_BASELINE_MIN_SEGMENTS,
    gap_min_duration_s: float = GAP_MIN_DURATION_S,
    gap_window_s: float = GAP_WINDOW_S,
    gap_level_drop_db: float = GAP_LEVEL_DROP_DB,
    gap_vocal_energy_ratio_threshold: float = GAP_VOCAL_ENERGY_RATIO_THRESHOLD,
    voicing_ratio_threshold: float = VOICING_RATIO_THRESHOLD,
    voicing_sustained_tone_hnr_db: float = SUSTAINED_TONE_HNR_DB,
    voicing_frame_level_drop_db: float = VOICING_FRAME_LEVEL_DROP_DB,
    voicing_min_measured_frames: int = VOICING_MIN_MEASURED_FRAMES,
    ffmpeg_runner: FfmpegRunner | None = None,
    transcript: transcript_witness.Transcript | None = None,
) -> AlignmentQualityReport:
    """Pure function *by default*: no audio, no model, no I/O. Runs every
    check below over ``result.segments`` (plus the optional
    ``low_confidence_words`` side channel -- see the module docstring's
    "Per-word confidence" section) and returns a structured
    :class:`AlignmentQualityReport`.

    The one exception is the vocal-energy check and its mirror (issues #71
    and #80): both are a no-op (and touch no audio, no ffmpeg, nothing)
    unless ``audio_path`` is given, which is why that parameter defaults to
    ``None`` -- every existing caller that never passes it keeps the
    pure-function contract exactly as before. See the module docstring's
    "Vocal-energy check" and "Voice-in-unplaced-gap check" sections for what
    each does and why they need to be the exception.

    Checks:
      - zero-length / near-zero-length segments
      - implausible words-per-second, both too high and too low
      - out-of-order or overlapping segments
      - a large gap within one lyric line (heuristic; see module docstring)
      - an isolated segment separated from the rest of the vocal by a very
        large gap (heuristic; see module docstring)
      - low-confidence words, if ``low_confidence_words`` is supplied
      - counterpoint segments, if the result carries any (issue #33) --
        on their own terms, see the module docstring
      - no vocal energy where a segment was placed, if ``audio_path`` is
        supplied (issue #71) -- see the module docstring
      - a voice-like span in a gap where nothing was placed, if
        ``audio_path`` is supplied (issue #80) -- see the module docstring's
        "Voice-in-unplaced-gap check" section
      - no *periodic* sound where a segment was placed, if ``audio_path`` is
        supplied (issue #96) -- the voiced-vs-unvoiced axis #71's brightness
        measure is blind to; see the module docstring's "Voiced-periodicity
        check" section
    """
    segments = result.segments
    # Duck-typed rather than imported: this module must not depend on the
    # alignment stage (which imports *this* one). A plain AlignmentResult
    # simply has no concurrent segments, which is the pre-#33 behaviour.
    concurrent: tuple[AlignedSegment, ...] = tuple(getattr(result, "concurrent_segments", ()))
    findings: list[Finding] = []

    for segment in segments:
        findings.extend(
            _check_duration_and_rate(
                segment, near_zero_duration_s, max_words_per_second, min_words_per_second
            )
        )

    for prev, cur in zip(segments, segments[1:], strict=False):
        findings.extend(_check_order_and_gap(prev, cur, intra_line_gap_s))

    findings.extend(_check_isolated_segments(segments, isolated_segment_gap_s))

    findings.extend(
        _check_low_confidence_words(
            low_confidence_words, low_word_confidence, critical_word_confidence
        )
    )
    findings.extend(
        _check_track_confidence(
            low_confidence_words, critical_word_confidence, track_confidence_collapse_fraction
        )
    )

    findings.extend(
        _check_counterpoint_segments(
            concurrent, near_zero_duration_s, max_words_per_second, min_words_per_second
        )
    )

    findings.extend(
        _check_vocal_energy(
            segments,
            audio_path,
            track_duration=result.track_duration,
            consonant_band_hz=consonant_band_hz,
            ratio_threshold=vocal_energy_ratio_threshold,
            min_duration_s=vocal_energy_min_duration_s,
            min_baseline_segments=vocal_energy_min_baseline_segments,
            gap_min_duration_s=gap_min_duration_s,
            gap_window_s=gap_window_s,
            gap_level_drop_db=gap_level_drop_db,
            gap_ratio_threshold=gap_vocal_energy_ratio_threshold,
            voicing_ratio_threshold=voicing_ratio_threshold,
            voicing_sustained_tone_hnr_db=voicing_sustained_tone_hnr_db,
            voicing_frame_level_drop_db=voicing_frame_level_drop_db,
            voicing_min_measured_frames=voicing_min_measured_frames,
            runner=ffmpeg_runner,
        )
    )

    if transcript is not None:
        findings.extend(_check_transcript(result, transcript))

    findings.sort(key=lambda f: (f.segment_index if f.segment_index is not None else -1, f.code))
    return AlignmentQualityReport(
        findings=tuple(findings),
        segment_count=len(segments),
        counterpoint_segment_count=len(concurrent),
        word_confidences=tuple(low_confidence_words),
    )


def _check_counterpoint_segments(
    concurrent: Sequence[AlignedSegment],
    near_zero_duration_s: float,
    max_words_per_second: float,
    min_words_per_second: float,
) -> list[Finding]:
    """Rate and span sanity for derived counterpoint segments (issue #33).

    Capped at WARNING, with counterpoint-specific codes, and never compared
    against the spine -- see the module docstring for why both of those are
    structural rather than a matter of taste. What this *can* catch is real
    and belongs to the lyrics file: a stream with more words than its spine
    span can plausibly hold means the block was mis-authored, and that is
    worth reading in the log before hours of GPU time.
    """
    findings: list[Finding] = []
    for segment in concurrent:
        duration = segment.end - segment.start
        if duration <= near_zero_duration_s:
            findings.append(
                Finding(
                    segment_index=segment.index,
                    start=segment.start,
                    end=segment.end,
                    severity=Severity.WARNING,
                    code=FINDING_COUNTERPOINT_SPAN,
                    message=(
                        f"counterpoint segment {segment.index} ({segment.start:.3f}s -> "
                        f"{segment.end:.3f}s) is only {duration * 1000:.0f}ms long -- its "
                        "spine span is too short to distribute this stream across"
                    ),
                )
            )
            continue

        word_count = len(segment.words) if segment.words else len(segment.text.split())
        if word_count == 0:
            continue
        words_per_second = word_count / duration
        if not (min_words_per_second <= words_per_second <= max_words_per_second):
            findings.append(
                Finding(
                    segment_index=segment.index,
                    start=segment.start,
                    end=segment.end,
                    severity=Severity.WARNING,
                    code=FINDING_COUNTERPOINT_RATE,
                    message=(
                        f"counterpoint segment {segment.index} ({segment.start:.3f}s -> "
                        f"{segment.end:.3f}s) places {word_count} word(s) in "
                        f"{duration:.3f}s ({words_per_second:.1f} words/sec, plausible "
                        f"range {min_words_per_second}-{max_words_per_second}). These "
                        "timings are derived from the spine's span, not measured, so "
                        "this points at the lyrics file: the concurrent stream and the "
                        "spine block it sits under are probably mismatched in length"
                    ),
                )
            )
    return findings


def _check_duration_and_rate(
    segment: AlignedSegment,
    near_zero_duration_s: float,
    max_words_per_second: float,
    min_words_per_second: float,
) -> list[Finding]:
    findings: list[Finding] = []
    duration = segment.end - segment.start

    if duration < 0:
        findings.append(
            Finding(
                segment_index=segment.index,
                start=segment.start,
                end=segment.end,
                severity=Severity.CRITICAL,
                code=FINDING_NEGATIVE_DURATION,
                message=(
                    f"segment {segment.index} ends ({segment.end:.3f}s) before it "
                    f"starts ({segment.start:.3f}s)"
                ),
            )
        )
        return findings

    if duration <= near_zero_duration_s:
        findings.append(
            Finding(
                segment_index=segment.index,
                start=segment.start,
                end=segment.end,
                severity=Severity.CRITICAL,
                code=FINDING_ZERO_LENGTH,
                message=(
                    f"segment {segment.index} ({segment.start:.3f}s -> {segment.end:.3f}s) "
                    f"is only {duration * 1000:.0f}ms long -- too short to contain real audio"
                ),
            )
        )
        return findings  # words-per-second is meaningless at this duration

    word_count = len(segment.words) if segment.words else len(segment.text.split())
    if word_count == 0:
        return findings

    words_per_second = word_count / duration
    if words_per_second > max_words_per_second:
        findings.append(
            Finding(
                segment_index=segment.index,
                start=segment.start,
                end=segment.end,
                severity=Severity.CRITICAL,
                code=FINDING_WPS_HIGH,
                message=(
                    f"segment {segment.index} ({segment.start:.3f}s -> {segment.end:.3f}s) places "
                    f"{word_count} word(s) in {duration:.3f}s ({words_per_second:.1f} words/sec, "
                    f"max plausible {max_words_per_second})"
                ),
            )
        )
    elif words_per_second < min_words_per_second:
        findings.append(
            Finding(
                segment_index=segment.index,
                start=segment.start,
                end=segment.end,
                severity=Severity.WARNING,
                code=FINDING_WPS_LOW,
                message=(
                    f"segment {segment.index} ({segment.start:.3f}s -> {segment.end:.3f}s) spends "
                    f"{duration:.3f}s on {word_count} word(s) ({words_per_second:.2f} words/sec, "
                    f"min plausible {min_words_per_second})"
                ),
            )
        )
    return findings


def _normalize_last_word(text: str) -> str:
    words = text.strip().split()
    if not words:
        return ""
    return words[-1].strip(".,!?;:\"'").lower()


def _check_order_and_gap(
    prev: AlignedSegment, cur: AlignedSegment, intra_line_gap_s: float
) -> list[Finding]:
    findings: list[Finding] = []

    if cur.start < prev.start:
        findings.append(
            Finding(
                segment_index=cur.index,
                related_segment_index=prev.index,
                start=cur.start,
                end=cur.end,
                severity=Severity.CRITICAL,
                code=FINDING_OUT_OF_ORDER,
                message=(
                    f"segment {cur.index} starts at {cur.start:.3f}s, before segment "
                    f"{prev.index} which starts at {prev.start:.3f}s"
                ),
            )
        )

    if cur.start < prev.end:
        findings.append(
            Finding(
                segment_index=cur.index,
                related_segment_index=prev.index,
                start=cur.start,
                end=cur.end,
                severity=Severity.CRITICAL,
                code=FINDING_OVERLAP,
                message=(
                    f"segment {cur.index} starts at {cur.start:.3f}s, before segment "
                    f"{prev.index} ends at {prev.end:.3f}s (overlap {prev.end - cur.start:.3f}s)"
                ),
            )
        )
        return findings  # the gap below is negative/meaningless while overlapping

    gap = cur.start - prev.end
    if gap > intra_line_gap_s:
        last_word = _normalize_last_word(prev.text)
        if last_word in CLAUSE_CONTINUATION_WORDS:
            findings.append(
                Finding(
                    segment_index=cur.index,
                    related_segment_index=prev.index,
                    start=cur.start,
                    end=cur.end,
                    severity=Severity.WARNING,
                    code=FINDING_SPLIT_LINE,
                    message=(
                        f"segment {prev.index} ends on '{last_word}' and segment {cur.index} "
                        f"begins {gap:.1f}s later -- looks like one lyric line split by a "
                        "mis-timed jump, not two distinct lines"
                    ),
                )
            )
    return findings


def _check_isolated_segments(
    segments: tuple[AlignedSegment, ...], isolated_segment_gap_s: float
) -> list[Finding]:
    """See the module docstring's "Known heuristic limitations" note: the
    first segment is never evaluated (a long intro is normal); the last
    segment is evaluated asymmetrically on gap-before alone."""
    findings: list[Finding] = []
    n = len(segments)

    for i, segment in enumerate(segments):
        if i == 0:
            continue
        gap_before = segment.start - segments[i - 1].end

        if i < n - 1:
            gap_after = segments[i + 1].start - segment.end
            isolated = gap_before > isolated_segment_gap_s and gap_after > isolated_segment_gap_s
        else:
            isolated = gap_before > isolated_segment_gap_s

        if isolated:
            findings.append(
                Finding(
                    segment_index=segment.index,
                    start=segment.start,
                    end=segment.end,
                    severity=Severity.CRITICAL,
                    code=FINDING_ISOLATED,
                    message=(
                        f"segment {segment.index} ({segment.start:.3f}s -> {segment.end:.3f}s) is "
                        f"separated from the nearest prior vocal activity by a {gap_before:.1f}s "
                        "gap -- consistent with a hallucinated lyric placed in an instrumental "
                        "passage"
                    ),
                )
            )
    return findings


def _check_low_confidence_words(
    low_confidence_words: Sequence[LowConfidenceWord],
    low_word_confidence: float,
    critical_word_confidence: float,
) -> list[Finding]:
    """One finding per *segment*, never one per word, and never CRITICAL on
    its own.

    Measured on the real track (2026-08-08, corrected transcript): stable-ts
    reported a median word probability of 0.76 -- but 24% of words sat below
    0.10 and 33% below 0.35. Forced alignment *places* a word whether or not
    the acoustic model is confident about it, and sung vocals over a full mix
    are exactly where that confidence collapses, so a low probability is
    weak evidence of a misplacement rather than proof of one. Emitting one
    CRITICAL per low word did two harmful things: it put hundreds of ERROR
    lines in front of the four findings that actually located a defect, and
    it would have made --strict-alignment refuse every real song.

    So: per-segment aggregation, capped at WARNING. The whole-track picture
    is the honest place for this signal, and it lives in
    :func:`_check_track_confidence` below.
    """
    by_segment: dict[int, list[LowConfidenceWord]] = {}
    for w in low_confidence_words:
        if w.probability < low_word_confidence:
            by_segment.setdefault(w.segment_index, []).append(w)

    findings: list[Finding] = []
    for segment_index, words in sorted(by_segment.items()):
        worst = min(words, key=lambda w: w.probability)
        findings.append(
            Finding(
                segment_index=segment_index,
                start=min(w.start for w in words),
                end=max(w.end for w in words),
                severity=Severity.WARNING,
                code=FINDING_LOW_CONFIDENCE,
                message=(
                    f"segment {segment_index}: {len(words)} word(s) below "
                    f"{low_word_confidence:.2f} alignment confidence "
                    f"(worst: '{worst.word.strip()}' at {worst.probability:.2f}). "
                    "Forced alignment places words it has weak evidence for, so this "
                    "is a hint about where to look, not proof of a misplacement"
                ),
            )
        )
    return findings


def _check_track_confidence(
    low_confidence_words: Sequence[LowConfidenceWord],
    critical_word_confidence: float,
    collapse_fraction: float,
) -> list[Finding]:
    """The aggregate that per-word findings cannot express: has confidence
    collapsed across the *whole* track?"""
    total = len(low_confidence_words)
    # A caller may hand over only the words it already suspects, which would
    # read as 100% starved on a perfectly good track. Require a real sample.
    if total < MIN_WORDS_FOR_COLLAPSE_CHECK:
        return []
    starved = sum(1 for w in low_confidence_words if w.probability < critical_word_confidence)
    fraction = starved / total
    if fraction < collapse_fraction:
        return []
    return [
        Finding(
            segment_index=None,
            start=0.0,
            end=0.0,
            severity=Severity.CRITICAL,
            code=FINDING_CONFIDENCE_COLLAPSE,
            message=(
                f"{starved}/{total} words ({fraction:.0%}) are below "
                f"{critical_word_confidence:.2f} alignment confidence -- the aligner had "
                "essentially no acoustic support across the track. Check that the audio, "
                "the lyrics and the language all match each other before rendering"
            ),
        )
    ]


# --------------------------------------------------------------------------- #
# Vocal-energy check (issue #71): the one check in this module that looks at
# the master audio itself. Everything above reasons about timing and text;
# this asks the question none of them can: is there a voice where a segment
# claims a lyric was sung?
#
# Method (measured, not assumed -- see VOCAL_ENERGY_RATIO_THRESHOLD's
# comment for the real numbers this is calibrated against):
#   1. decode the master once to mono 16kHz (ffmpeg is already a hard
#      project dependency; no new one added);
#   2. for each placed segment long enough to trust
#      (MIN_SEGMENT_DURATION_FOR_VOCAL_ENERGY_S), measure the share of its
#      total spectral energy that sits above CONSONANT_BAND_HZ -- via
#      ffmpeg's own `highpass` + `astats` filters (RMS power ratio), not a
#      new FFT dependency;
#   3. compare each segment's share against the *median* share of this
#      track's other qualifying segments (its own self-calibrated
#      baseline -- see VOCAL_ENERGY_RATIO_THRESHOLD's docstring for why
#      median, not mean or max);
#   4. flag a segment sitting at a small fraction of that baseline.
#
# Impure by necessity (needs ffmpeg + the audio file), which is why it is
# the one exception to evaluate_alignment_quality's "pure function" contract
# -- see that function's docstring. Every failure mode degrades to "skip
# this check" with a logged reason, never a crash: a quality check must
# never be the thing that takes an alignment run down (global standard).
#
# Its mirror, issue #80 (see the module docstring's "Voice-in-unplaced-gap
# check" section and GAP_VOCAL_ENERGY_RATIO_THRESHOLD's docstring), lives in
# `_enumerate_unplaced_gaps` / `_check_unplaced_gaps` just below and is
# invoked from inside `_check_vocal_energy` -- same decode, same
# per-segment shares, no second entry point.
# --------------------------------------------------------------------------- #

FfmpegRunner = Callable[[Sequence[str]], "subprocess.CompletedProcess"]

_RMS_LEVEL_DB_RE = re.compile(r"RMS level dB:\s*(-?[\d.]+|-inf)")


def _default_ffmpeg_runner(args: Sequence[str]) -> subprocess.CompletedProcess:
    """Real ffmpeg invocation. Never used by unit tests -- injected out via
    ``ffmpeg_runner=``, same seam as assembly.py's ``SubprocessRunner``."""
    return subprocess.run(list(args), capture_output=True, check=False)


def _ffmpeg_stderr_text(proc: subprocess.CompletedProcess) -> str:
    stderr = proc.stderr if proc.stderr is not None else b""
    return stderr if isinstance(stderr, str) else stderr.decode("utf-8", errors="replace")


def _rms_level_db(
    audio_path: Path,
    start: float,
    duration: float,
    *,
    highpass_hz: float | None,
    runner: FfmpegRunner,
) -> float | None:
    """Runs ffmpeg's ``astats`` filter over ``[start, start + duration)`` of
    ``audio_path``, optionally highpass-filtered at ``highpass_hz`` first,
    and returns the reported Overall RMS level in dB. ``None`` on any
    failure -- non-zero exit, an OSError launching the process, unparseable
    output, or pure digital silence (``-inf``, against/of which a ratio is
    meaningless) -- callers treat that as "this window can't be measured",
    never as evidence in either direction."""
    filt = "aformat=channel_layouts=mono"
    if highpass_hz is not None:
        filt += f",highpass=f={highpass_hz}"
    filt += ",astats=metadata=0:length=0"
    args = [
        "ffmpeg",
        "-hide_banner",
        "-nostdin",
        "-ss",
        f"{start:.6f}",
        "-t",
        f"{duration:.6f}",
        "-i",
        str(audio_path),
        "-af",
        filt,
        "-f",
        "null",
        "-",
    ]
    try:
        proc = runner(args)
    except OSError:
        logger.warning(
            "alignment_quality: ffmpeg invocation failed analyzing %s [%.3fs, %.3fs) -- "
            "skipping this window's vocal-energy measurement",
            audio_path,
            start,
            start + duration,
            exc_info=True,
        )
        return None
    if proc.returncode != 0:
        logger.warning(
            "alignment_quality: ffmpeg exited %s analyzing %s [%.3fs, %.3fs) -- skipping "
            "this window's vocal-energy measurement; stderr=%s",
            proc.returncode,
            audio_path,
            start,
            start + duration,
            _ffmpeg_stderr_text(proc)[-500:],
        )
        return None
    match = _RMS_LEVEL_DB_RE.search(_ffmpeg_stderr_text(proc))
    if not match or match.group(1) == "-inf":
        return None
    return float(match.group(1))


def _measure_window(
    audio_path: Path,
    start: float,
    end: float,
    *,
    consonant_band_hz: float,
    runner: FfmpegRunner,
) -> tuple[float, float] | None:
    """Returns ``(total_db, consonant_band_share)`` for one window in exactly
    two ffmpeg ``astats`` calls: a full-band RMS level in dB, and this
    window's share of total spectral energy sitting above
    ``consonant_band_hz`` as a power ratio (``10 ** ((hf_db - total_db) /
    10)``). ``None`` if either measurement failed.

    Both #71's placed-segment check and #80's unplaced-gap check need the
    share; #80 also needs the full-band level for its own gate
    (GAP_LEVEL_DROP_DB) -- and that level is already computed as part of
    getting the share (it's the same ``total_db`` the ratio divides by), so
    returning it here instead of discarding it costs nothing extra: still
    two ffmpeg calls per window, not three or four."""
    duration = end - start
    if duration <= 0:
        return None
    total_db = _rms_level_db(audio_path, start, duration, highpass_hz=None, runner=runner)
    if total_db is None:
        return None
    hf_db = _rms_level_db(
        audio_path, start, duration, highpass_hz=consonant_band_hz, runner=runner
    )
    if hf_db is None:
        return None
    return total_db, 10 ** ((hf_db - total_db) / 10)


def _enumerate_unplaced_gaps(
    segments: tuple[AlignedSegment, ...],
    track_duration: float,
    gap_min_duration_s: float,
) -> list[tuple[float, float]]:
    """Spans of the track no placed segment covers, sorted and de-
    overlapped -- ``prev = max(prev, segment.end)`` so segments that overlap
    (which happens; see FINDING_OVERLAP) don't produce a spurious negative-
    length "gap". Only spans ``>= gap_min_duration_s`` are returned.

    The trailing span after the last segment is enumerated exactly like any
    other gap -- deliberately not special-cased away the way
    ``_check_isolated_segments`` treats the *first* segment. A silent tail
    after the music ends is the trap issue #80 documents (broadband noise
    scoring a higher consonant-band ratio than a real vocal): it must be
    measured and rejected by the level gate (GAP_LEVEL_DROP_DB), not
    excluded from consideration before that gate gets a chance to work."""
    gaps: list[tuple[float, float]] = []
    prev = 0.0
    for segment in sorted(segments, key=lambda s: s.start):
        if segment.start - prev >= gap_min_duration_s:
            gaps.append((prev, segment.start))
        prev = max(prev, segment.end)
    if track_duration - prev >= gap_min_duration_s:
        gaps.append((prev, track_duration))
    return gaps


def _check_unplaced_gaps(
    segments: tuple[AlignedSegment, ...],
    audio_path: Path,
    *,
    track_duration: float,
    shares: dict[int, float],
    levels: dict[int, float],
    consonant_band_hz: float,
    runner: FfmpegRunner,
    min_baseline_segments: int,
    gap_min_duration_s: float,
    gap_window_s: float,
    gap_level_drop_db: float,
    gap_ratio_threshold: float,
) -> list[Finding]:
    """Issue #80: the mirror of the per-segment check above -- "is there a
    voice where nothing was placed", instead of "is there a voice where
    something was". See the module docstring's "Voice-in-unplaced-gap check"
    section and GAP_VOCAL_ENERGY_RATIO_THRESHOLD's docstring for the
    calibration and the honesty requirement this check carries: a HIGH
    consonant-band ratio is a candidate worth a human ear, never proof of a
    voice, so this is WARNING-only regardless of how high the ratio is.

    ``shares``/``levels`` are the *placed*-segment measurements the caller
    (``_check_vocal_energy``) already computed for its own check -- reused
    here as the self-calibrated baseline rather than decoding or measuring
    those spans again.
    """
    if len(shares) < min_baseline_segments:
        return []  # not enough of a baseline on this track to calibrate against
    baseline_share = statistics.median(shares.values())
    if baseline_share <= 0:
        return []
    median_level_db = statistics.median(levels.values())
    level_floor_db = median_level_db - gap_level_drop_db

    findings: list[Finding] = []
    gaps = _enumerate_unplaced_gaps(segments, track_duration, gap_min_duration_s)
    for gap_start, gap_end in gaps:
        gap_len = gap_end - gap_start
        window_count = max(1, int(gap_len // gap_window_s))
        window_len = gap_len / window_count

        peak_share: float | None = None
        peak_start = peak_end = peak_db = 0.0
        for i in range(window_count):
            win_start = gap_start + i * window_len
            win_end = gap_start + (i + 1) * window_len
            measurement = _measure_window(
                audio_path, win_start, win_end, consonant_band_hz=consonant_band_hz, runner=runner
            )
            if measurement is None:
                continue  # this window's own measurement failed -- already logged
            win_db, win_share = measurement
            if win_db < level_floor_db:
                continue  # gated out: too quiet for a share ratio to mean anything (#80)
            if peak_share is None or win_share > peak_share:
                peak_share, peak_start, peak_end, peak_db = win_share, win_start, win_end, win_db

        if peak_share is None:
            continue  # every window unmeasurable or gated out by level -- no finding
        ratio = peak_share / baseline_share
        if ratio < gap_ratio_threshold:
            continue

        findings.append(
            Finding(
                segment_index=None,
                start=gap_start,
                end=gap_end,
                severity=Severity.WARNING,
                code=FINDING_VOICE_IN_UNPLACED_GAP,
                message=(
                    f"unplaced gap {gap_start:.3f}s -> {gap_end:.3f}s ({gap_len:.1f}s, no "
                    "aligned segment covers it) has a window that looks like a voice: "
                    f"{peak_start:.3f}s -> {peak_end:.3f}s scores consonant-band share "
                    f"{peak_share:.4f} at {peak_db:.1f}dB, against this track's own "
                    f"placed-segment median of {baseline_share:.4f} ({ratio:.2f}x baseline, "
                    f"threshold {gap_ratio_threshold:.2f}x). Listen to that window by hand -- "
                    "a high consonant-band ratio is not proof of a voice the way a low one is "
                    "proof of its absence (cymbals, hi-hat and a bright lead guitar live in "
                    "the same band), only a candidate worth a human ear. If this fires often "
                    "on a track, alignment_model_size is probably too small for this song "
                    "(issue #80)"
                ),
            )
        )
    return findings


@dataclass(frozen=True)
class TrackVoicing:
    """Everything one pass of :func:`measure_placed_segment_voicing` produced.

    ``audio`` is carried so a caller that wants to score an *extra* span --
    a window an operator names by hand while calibrating -- measures it
    against the same decode and the same ``level_floor_dbfs`` the placed
    segments were judged with, instead of building a second, subtly different
    measurement of the same track."""

    audio: voicing.PcmAudio
    by_segment_index: dict[int, voicing.SegmentVoicing]
    level_floor_dbfs: float


def measure_placed_segment_voicing(
    decoded_path: str | Path,
    segments: Sequence[AlignedSegment],
    *,
    min_duration_s: float = MIN_SEGMENT_DURATION_FOR_VOCAL_ENERGY_S,
    frame_level_drop_db: float = VOICING_FRAME_LEVEL_DROP_DB,
) -> TrackVoicing:
    """Measure every long-enough placed segment's voicing over an already
    decoded mono-16kHz WAV (issue #96).

    Split out of the check below so the check and
    :mod:`music_video_maker.calibrate_voicing` share one implementation of
    "how this track is measured" -- the same reasoning issue #79 factored
    ``_words_attributed_to`` out for, and the same reasoning
    ``authoring.plan.check_plan`` runs the render's own loaders rather than a
    copy of them. A calibration that measures the track differently from the
    check it is calibrating is worse than no calibration.

    The level floor is derived from the *median* of the qualifying segments'
    own RMS, so it self-calibrates per track the way #71's baseline does, and
    it is returned so a caller can print it beside the numbers it produced.
    Raises :class:`voicing.VoicingUnavailable` if the decode cannot be read;
    callers degrade to "skip", never to a crash.
    """
    audio = voicing.load_mono_pcm16(decoded_path)
    candidates = [s for s in segments if s.end - s.start >= min_duration_s]
    levels = [voicing.span_level_dbfs(audio, s.start, s.end) for s in candidates]
    finite = [db for db in levels if db > -float("inf")]
    if not finite:
        return TrackVoicing(audio=audio, by_segment_index={}, level_floor_dbfs=-float("inf"))
    level_floor_dbfs = statistics.median(finite) - frame_level_drop_db

    measured: dict[int, voicing.SegmentVoicing] = {}
    for segment in candidates:
        result = voicing.measure_span(
            audio, segment.start, segment.end, level_floor_dbfs=level_floor_dbfs
        )
        if result is not None:
            measured[segment.index] = result
    return TrackVoicing(
        audio=audio, by_segment_index=measured, level_floor_dbfs=level_floor_dbfs
    )


def decode_to_mono_16khz_args(audio_path: str | Path, out_path: str | Path) -> list[str]:
    """The one ffmpeg command line this module decodes a master with.

    Named and shared rather than written twice: the check below and
    :mod:`music_video_maker.calibrate_voicing` must measure the same samples,
    and a second copy of this argv is exactly how a calibration comes to be
    run against a slightly different decode than the check it calibrates."""
    return [
        "ffmpeg",
        "-hide_banner",
        "-nostdin",
        "-y",
        "-i",
        str(audio_path),
        "-ac",
        "1",
        "-ar",
        "16000",
        str(out_path),
    ]


def _check_voiced_periodicity(
    segments: tuple[AlignedSegment, ...],
    decoded_path: Path,
    *,
    min_duration_s: float,
    min_baseline_segments: int,
    ratio_threshold: float,
    sustained_tone_hnr_db: float,
    frame_level_drop_db: float,
    min_measured_frames: int,
) -> list[Finding]:
    """Issue #96: is the sound where this lyric was placed *periodic*?

    #71 asks whether it is bright and #80 asks the same question of the gaps;
    neither can tell a fricative from a plucked string. See the module
    docstring's "Voiced-periodicity check" section for the measured failure
    and for why this is a WARNING that ``--strict-alignment`` never refuses on.

    Every failure mode degrades to "skip this check" with a logged reason --
    an unreadable decode, too few measurable segments to build a baseline
    from, a segment whose frames were all gated out. That last one is
    recorded as *unmeasured*, never as unvoiced (#93).
    """
    try:
        track = measure_placed_segment_voicing(
            decoded_path,
            segments,
            min_duration_s=min_duration_s,
            frame_level_drop_db=frame_level_drop_db,
        )
    except voicing.VoicingUnavailable as exc:
        logger.warning(
            "alignment_quality: skipping the voiced-periodicity check (issue #96) -- %s; "
            "every other alignment-quality check still ran",
            exc,
        )
        return []

    measured = track.by_segment_index
    judged = {
        index: m for index, m in measured.items() if m.frames_measured >= min_measured_frames
    }
    unmeasured = sorted(set(measured) - set(judged))
    if unmeasured:
        logger.info(
            "alignment_quality: %d placed segment(s) %s had fewer than %d analysis frame(s) "
            "above the %.1fdBFS level floor, so the voiced-periodicity check (issue #96) "
            "recorded them as UNMEASURED rather than unvoiced -- their level, not their "
            "voice, is what that says, and issue #71's check already owns the level question",
            len(unmeasured),
            unmeasured,
            min_measured_frames,
            track.level_floor_dbfs,
        )
    if len(judged) <= min_baseline_segments:
        logger.info(
            "alignment_quality: only %d placed segment(s) could be measured for voiced "
            "periodicity (issue #96); a baseline needs more than %d, so the check is skipped "
            "rather than compared against noise",
            len(judged),
            min_baseline_segments,
        )
        return []

    by_index = {segment.index: segment for segment in segments}
    findings: list[Finding] = []
    for index in sorted(judged):
        this = judged[index]
        others = [m.voiced_fraction for other, m in judged.items() if other != index]
        if len(others) < min_baseline_segments:
            continue
        baseline = statistics.median(others)
        if baseline <= 0:
            continue
        if this.hnr_db >= sustained_tone_hnr_db:
            segment = by_index[index]
            findings.append(
                Finding(
                    segment_index=index,
                    start=segment.start,
                    end=segment.end,
                    severity=Severity.WARNING,
                    code=FINDING_SUSTAINED_TONE,
                    message=(
                        f"segment {index} ({segment.start:.3f}s -> {segment.end:.3f}s) is "
                        f"more harmonic than a voice: {this.hnr_db:.1f}dB HNR (median NCCF "
                        f"{this.median_nccf:.3f}) across {this.frames_measured} audible "
                        f"analysis frame(s) at {this.level_dbfs:.1f}dBFS, against a floor of "
                        f"{sustained_tone_hnr_db:.1f}dB. A sung vowel carries breath, onset "
                        "noise and vibrato; a plucked string or a sustained tone does not, so "
                        "the segment reading MOST like a textbook voice is the one least "
                        "likely to be one. On the master this floor was calibrated against, "
                        "the two known phantoms scored 21.9 and 12.5dB and the most harmonic "
                        "sung line reached 7.5 (issue #96). A lyric may be placed here over "
                        "an instrument that is not singing it"
                    ),
                )
            )
            continue
        ratio = this.voiced_fraction / baseline
        if ratio >= ratio_threshold:
            continue
        segment = by_index[index]
        jitter = (
            f"{this.f0_jitter_pct:.2f}%"
            if this.f0_jitter_pct is not None
            else "n/a (no voiced frame)"
        )
        f0_span = (
            f"{this.f0_span_semitones:.2f} semitones"
            if this.f0_span_semitones is not None
            else "n/a (no voiced frame)"
        )
        findings.append(
            Finding(
                segment_index=index,
                start=segment.start,
                end=segment.end,
                severity=Severity.WARNING,
                code=FINDING_NO_VOICED_PERIODICITY,
                message=(
                    f"segment {index} ({segment.start:.3f}s -> {segment.end:.3f}s) carries "
                    f"audible sound that is not periodic: {this.voiced_fraction:.0%} of its "
                    f"{this.frames_measured} audible analysis frame(s) are voiced, against "
                    f"this track's own median of {baseline:.0%} across {len(others)} other "
                    f"placed segment(s) ({ratio:.0%} of it, threshold {ratio_threshold:.0%}); "
                    f"median NCCF {this.median_nccf:.3f} ({this.hnr_db:.1f}dB HNR) at "
                    f"{this.level_dbfs:.1f}dBFS. Brightness (issue #71) cannot see this axis "
                    "and periodicity cannot see the other one: a sustained pitched instrument "
                    "reads as voiced here, so a passing score is not evidence of a voice. "
                    f"For that question this segment's period jitter is {jitter} and its F0 "
                    f"spread is {f0_span} -- reported, deliberately not thresholded (#96)"
                ),
            )
        )
    return findings


def timing_unverified_chunks(
    chunks: Sequence[AudioChunk],
    report: AlignmentQualityReport,
    *,
    word_floor: float = LOW_WORD_CONFIDENCE,
    share: float = TIMING_UNVERIFIED_SHARE,
    pinned_segments: Collection[int] = (),
) -> dict[int, TimingUnverified]:
    """Sung chunks whose timing the aligner could not verify (issue #104 (a)).

    A word belongs to the chunk containing its midpoint, so each word is counted
    in exactly one chunk. A chunk is flagged when at least ``share`` of its words
    have a probability under ``word_floor``. Instrumental chunks and chunks with
    no scored words are never flagged. Words of ``pinned_segments`` (segments an
    ``[[alignment_override]]`` already pins) are not counted: the aligner's doubt
    about them was answered by a human, and flagging them again would send the
    operator back to a span they just fixed. Pure and read-only: the verdict is for the
    operator and for ``run_state.json``, and changes nothing about slicing or
    rendering (#104's strict mode and span proposals are separate decisions).
    """
    flagged: dict[int, TimingUnverified] = {}
    for chunk in chunks:
        if chunk.is_instrumental:
            continue
        words = [
            w
            for w in report.word_confidences
            if chunk.start <= (w.start + w.end) / 2.0 < chunk.end
            and w.segment_index not in pinned_segments
        ]
        low = [w for w in words if w.probability < word_floor]
        if not words or len(low) / len(words) < share:
            continue
        worst = min(words, key=lambda w: w.probability)
        flagged[chunk.chunk_id] = TimingUnverified(
            chunk_id=chunk.chunk_id,
            start=chunk.start,
            end=chunk.end,
            word_count=len(words),
            low_word_count=len(low),
            worst_word=worst.word.strip(),
            worst_probability=worst.probability,
            word_floor=word_floor,
            share_threshold=share,
        )
    return flagged


def log_timing_unverified(
    flagged: dict[int, TimingUnverified], *, can_override: bool
) -> None:
    """One WARNING naming every flagged chunk, and (for a timeline that honours
    them) where the fix lives. Silent when nothing is flagged."""
    if not flagged:
        return
    spans = "; ".join(
        f"chunk {e.chunk_id} ({e.start:.2f}-{e.end:.2f}s, {e.low_word_count}/{e.word_count} "
        f"words under {e.word_floor:.2f}, worst '{e.worst_word}' at {e.worst_probability:.2f})"
        for e in flagged.values()
    )
    pointer = (
        "; if listening shows a span is off, pin it with [[alignment_override]] (issue #42)"
        if can_override
        else ""
    )
    logger.warning(
        "%d sung chunk(s) have timing unverified -- the aligner had weak evidence for at "
        "least %.0f%% of their words, so lip-sync there may not match. This is a prompt to "
        "listen, not proof of a defect, and it does not change the render: %s%s",
        len(flagged),
        next(iter(flagged.values())).share_threshold * 100,
        spans,
        pointer,
    )


class UnverifiedTimingError(RuntimeError):
    """Strict-mode refusal (issue #104 (b)): at least one sung segment has too
    little acoustic support for its timing and no ``[[alignment_override]]``
    covers it. Carries the offending segments so a caller can report them."""

    def __init__(self, segments: Sequence[UnverifiedSegment]) -> None:
        self.segments = tuple(segments)
        lines = "\n".join(
            f"  segment {s.segment_index} ({s.start:.2f}-{s.end:.2f}s, "
            f"{s.low_word_count}/{s.word_count} words under {s.word_floor:.2f}): "
            f"{_excerpt(s.text)}"
            for s in self.segments
        )
        super().__init__(
            f"strict_alignment: {len(self.segments)} sung segment(s) have timing the "
            f"aligner could not verify (at least {self.segments[0].share_threshold:.0%} of "
            f"their words score under the {self.segments[0].word_floor:.2f} confidence "
            "floor), and lip-sync is rendered from these times. Nothing has been "
            f"rendered.\n{lines}\n"
            "Listen to each span. If it is wrong, pin it with [[alignment_override]] "
            "(issue #42); `python -m music_video_maker.override_proposals --config "
            "run.toml` proposes spans from stem energy for you to check by ear. If it "
            "is right, pin it with the same span to confirm it, or drop strict_alignment "
            "to render with a warning instead (issue #104)."
        )


@dataclass(frozen=True)
class UnverifiedSegment:
    segment_index: int
    start: float
    end: float
    text: str
    word_count: int
    low_word_count: int
    word_floor: float
    share_threshold: float


def _excerpt(text: str, limit: int = 60) -> str:
    text = " ".join(text.split())
    return repr(text if len(text) <= limit else text[: limit - 1] + "\u2026")


def unverified_segments(
    segments: Sequence[AlignedSegment],
    report: AlignmentQualityReport,
    *,
    word_floor: float = LOW_WORD_CONFIDENCE,
    share: float = TIMING_UNVERIFIED_SHARE,
    pinned_segments: Collection[int] = (),
) -> list[UnverifiedSegment]:
    """Sung segments with at least ``share`` of their words under ``word_floor``
    (issue #104 (b)): the per-segment form of (a)'s per-chunk rule. Segments in
    ``pinned_segments`` (an ``[[alignment_override]]`` is the operator's confirmed
    truth) and segments with no scored words are never returned."""
    by_index = {s.index: s for s in segments}
    scores: dict[int, list[float]] = {}
    for w in report.word_confidences:
        if w.segment_index in by_index and w.segment_index not in pinned_segments:
            scores.setdefault(w.segment_index, []).append(w.probability)
    found = []
    for index in sorted(scores):
        probs = scores[index]
        low = sum(p < word_floor for p in probs)
        if low / len(probs) < share:
            continue
        seg = by_index[index]
        found.append(
            UnverifiedSegment(
                segment_index=index,
                start=seg.start,
                end=seg.end,
                text=seg.text,
                word_count=len(probs),
                low_word_count=low,
                word_floor=word_floor,
                share_threshold=share,
            )
        )
    return found


def raise_if_unverified_timing(
    segments: Sequence[AlignedSegment],
    report: AlignmentQualityReport,
    *,
    strict: bool,
    word_floor: float = LOW_WORD_CONFIDENCE,
    share: float = TIMING_UNVERIFIED_SHARE,
    pinned_segments: Collection[int] = (),
) -> None:
    """No-op unless ``strict``; then raises :class:`UnverifiedTimingError` naming
    every unverified, un-pinned sung segment (issue #104 (b)). Default (non-strict)
    runs keep the (a) warning and never reach this refusal."""
    if not strict:
        return
    found = unverified_segments(
        segments, report, word_floor=word_floor, share=share, pinned_segments=pinned_segments
    )
    if found:
        logger.error("Refusing to continue: %d unverified sung segment(s)", len(found))
        raise UnverifiedTimingError(found)


def suspect_segment_indices(report: AlignmentQualityReport) -> frozenset[int]:
    """Indices of segments this report doubts the *existence of a voice* under.

    The set a downstream stage should consult before treating an aligned
    segment as ground truth -- issue #92's own "still owed": the cross-
    character merge detector reads the aligner's segments as truth, so on
    "Deathless" two of its three "character merges" were really phantoms
    (#96), and the words it dropped as "the other singer's" were words nobody
    sings.

    Deliberately narrow: see :data:`PHANTOM_SUSPECT_CODES` for which findings
    qualify and, more importantly, which one does not.
    """
    return frozenset(
        finding.segment_index
        for finding in report.findings
        if finding.code in PHANTOM_SUSPECT_CODES and finding.segment_index is not None
    )


def _check_crammed_lines(
    segments: tuple[AlignedSegment, ...], decoded_wav: Path, track_duration: float
) -> list[Finding]:
    """Issue #132: a line crammed onto the previous phrase's tail before a long break, and a
    held last word carried across a silence (two findings, one module).
    The logic lives in :mod:`crammed_lines` (imported here, late, because it imports this
    module); this only reads the already-decoded mono wav and degrades to no findings."""
    try:
        from music_video_maker import crammed_lines, voicing

        audio = voicing.load_mono_pcm16(decoded_wav)
        return crammed_lines.crammed_findings(segments, audio, track_duration)
    except Exception:  # a quality check must never take an alignment run down
        logger.warning("alignment_quality: crammed-line check (issue #132) skipped",
                       exc_info=True)
        return []


def _check_vocal_energy(
    segments: tuple[AlignedSegment, ...],
    audio_path: str | Path | None,
    *,
    track_duration: float,
    consonant_band_hz: float,
    ratio_threshold: float,
    min_duration_s: float,
    min_baseline_segments: int,
    gap_min_duration_s: float,
    gap_window_s: float,
    gap_level_drop_db: float,
    gap_ratio_threshold: float,
    voicing_ratio_threshold: float,
    voicing_sustained_tone_hnr_db: float,
    voicing_frame_level_drop_db: float,
    voicing_min_measured_frames: int,
    runner: FfmpegRunner | None,
) -> list[Finding]:
    """See the section docstring above. No-op (no I/O at all) when
    ``audio_path`` is ``None`` -- this is what keeps
    ``evaluate_alignment_quality`` a pure function for every caller that
    doesn't pass one. Runs both #71's placed-segment check and #80's
    unplaced-gap mirror, sharing one decode and one set of per-segment
    measurements between them."""
    if audio_path is None or not segments:
        return []

    active_runner: FfmpegRunner = runner if runner is not None else _default_ffmpeg_runner
    audio_path = Path(audio_path)

    if shutil.which("ffmpeg") is None:
        logger.warning(
            "alignment_quality: ffmpeg not found on PATH -- skipping the vocal-energy "
            "check (issue #71); every other alignment-quality check still ran"
        )
        return []
    if not audio_path.exists():
        logger.warning(
            "alignment_quality: master audio %s not found -- skipping the vocal-energy "
            "check (issue #71); every other alignment-quality check still ran",
            audio_path,
        )
        return []

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
            tmp_path = Path(tmp_file.name)

        decode_args = decode_to_mono_16khz_args(audio_path, tmp_path)
        try:
            decode_proc = active_runner(decode_args)
        except OSError:
            logger.warning(
                "alignment_quality: could not launch ffmpeg to decode %s to mono 16kHz -- "
                "skipping the vocal-energy check (issue #71)",
                audio_path,
                exc_info=True,
            )
            return []
        if decode_proc.returncode != 0:
            logger.warning(
                "alignment_quality: ffmpeg exited %s decoding %s to mono 16kHz -- skipping "
                "the vocal-energy check (issue #71); stderr=%s",
                decode_proc.returncode,
                audio_path,
                _ffmpeg_stderr_text(decode_proc)[-500:],
            )
            return []

        shares: dict[int, float] = {}
        levels: dict[int, float] = {}
        for segment in segments:
            if segment.end - segment.start < min_duration_s:
                continue  # too short for a trustworthy spectral estimate either way
            measurement = _measure_window(
                tmp_path,
                segment.start,
                segment.end,
                consonant_band_hz=consonant_band_hz,
                runner=active_runner,
            )
            if measurement is not None:
                levels[segment.index], shares[segment.index] = measurement

        findings: list[Finding] = []
        for segment in segments:
            if segment.end - segment.start < min_duration_s:
                continue
            this_share = shares.get(segment.index)
            if this_share is None:
                continue  # this window's own measurement failed -- already logged
            others = [share for idx, share in shares.items() if idx != segment.index]
            if len(others) < min_baseline_segments:
                continue  # not enough of a baseline on this track to calibrate against
            baseline = statistics.median(others)
            if baseline <= 0:
                continue
            ratio = this_share / baseline
            if ratio < ratio_threshold:
                findings.append(
                    Finding(
                        segment_index=segment.index,
                        start=segment.start,
                        end=segment.end,
                        severity=Severity.CRITICAL,
                        code=FINDING_NO_VOCAL_ENERGY,
                        message=(
                            f"segment {segment.index} ({segment.start:.3f}s -> "
                            f"{segment.end:.3f}s) has almost no energy above "
                            f"{consonant_band_hz:.0f}Hz -- consonant-band share "
                            f"{this_share:.4f} against this track's own median of "
                            f"{baseline:.4f} across {len(others)} other placed "
                            f"segment(s) ({ratio:.0%} of it, threshold "
                            f"{ratio_threshold:.0%}). Consonants live above this band; a "
                            "lyric placed where essentially none survive is the acoustic "
                            "signature of a hallucinated placement, not a quiet one "
                            "(issue #71)"
                        ),
                    )
                )

        findings.extend(
            _check_unplaced_gaps(
                segments,
                tmp_path,
                track_duration=track_duration,
                shares=shares,
                levels=levels,
                consonant_band_hz=consonant_band_hz,
                runner=active_runner,
                min_baseline_segments=min_baseline_segments,
                gap_min_duration_s=gap_min_duration_s,
                gap_window_s=gap_window_s,
                gap_level_drop_db=gap_level_drop_db,
                gap_ratio_threshold=gap_ratio_threshold,
            )
        )
        findings.extend(
            _check_voiced_periodicity(
                segments,
                tmp_path,
                min_duration_s=min_duration_s,
                min_baseline_segments=min_baseline_segments,
                ratio_threshold=voicing_ratio_threshold,
                sustained_tone_hnr_db=voicing_sustained_tone_hnr_db,
                frame_level_drop_db=voicing_frame_level_drop_db,
                min_measured_frames=voicing_min_measured_frames,
            )
        )
        findings.extend(_check_crammed_lines(segments, tmp_path, track_duration))
        return findings
    except Exception:
        logger.exception(
            "alignment_quality: vocal-energy check failed unexpectedly for %s -- skipping "
            "it; every other alignment-quality check still ran",
            audio_path,
        )
        return []
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                logger.warning(
                    "alignment_quality: could not remove temp file %s", tmp_path, exc_info=True
                )


# --------------------------------------------------------------------------- #
# Logging + optional refusal.
# --------------------------------------------------------------------------- #


def _check_transcript(
    result: AlignmentResult, transcript: transcript_witness.Transcript
) -> list[Finding]:
    """Issue #105 part 2 -- see the module docstring's last section."""
    comparison = transcript_witness.compare(result, transcript)
    texts = {segment.index: segment.text for segment in result.segments}
    ends = {segment.index: segment.end for segment in result.segments}
    findings: list[Finding] = []
    for d in comparison.disagreements:
        text = texts[d.segment_index]
        if d.basis == "matched":
            detail = (
                f"the vocal-stem transcript heard its words at {d.heard_start:.1f}s "
                f"({d.offset:+.1f}s, median over {d.matched_words} matched word(s))"
            )
        else:
            side = "after" if d.offset > 0 else "before"
            detail = (
                f"{side} the singing its neighbouring lines were heard in (bound "
                f"{d.heard_start:.1f}s, {d.offset:+.1f}s); too few of its own words matched "
                "the transcript to place it directly"
            )
        findings.append(
            Finding(
                segment_index=d.segment_index,
                start=d.placed_start,
                end=ends[d.segment_index],
                severity=Severity.WARNING,
                code="transcript_disagreement",
                message=(
                    f"segment {d.segment_index} {text!r} is placed at {d.placed_start:.1f}s, "
                    f"but {detail}. The aligner's timing stands -- listen at both times "
                    "(issue #105)"
                ),
            )
        )
    for passage in comparison.passages:
        if passage.kind == "sung_not_written":
            repeat = (
                f" -- it repeats segment {passage.resembles_segment} "
                f"{texts[passage.resembles_segment]!r}; if that is sung again here, write "
                "the repeat out in the lyrics file"
                if passage.resembles_segment is not None
                else " -- an unwritten line, or the transcript mishearing at length"
            )
            findings.append(
                Finding(
                    segment_index=None,
                    related_segment_index=passage.resembles_segment,
                    start=passage.start,
                    end=passage.end,
                    severity=Severity.WARNING,
                    code="transcript_sung_not_written",
                    message=(
                        f"{passage.start:.1f}s -> {passage.end:.1f}s: the vocal stem has "
                        f"singing no lyric line covers: {passage.text!r}{repeat} (issue #105)"
                    ),
                )
            )
        else:
            findings.append(
                Finding(
                    segment_index=passage.segment_indices[0] if passage.segment_indices else None,
                    start=passage.start,
                    end=passage.end,
                    severity=Severity.WARNING,
                    code="transcript_written_not_sung",
                    message=(
                        f"segment(s) {list(passage.segment_indices)} ({passage.text!r}) are in "
                        "the lyrics file, but the transcript heard nothing in their place "
                        "between the lines either side -- a line that is not sung, or two "
                        "voices at once (a transcript hears one) (issue #105)"
                    ),
                )
            )
    return findings


def format_summary(report: AlignmentQualityReport) -> str:
    """One-line human-readable summary, suitable for an INFO log line."""
    counts = report.counts_by_severity()
    counterpoint = (
        f" (+{report.counterpoint_segment_count} counterpoint segment(s))"
        if report.counterpoint_segment_count
        else ""
    )
    return (
        f"Alignment quality: {report.segment_count} segment(s){counterpoint}, "
        f"{counts[Severity.CRITICAL]} critical, {counts[Severity.WARNING]} warning "
        f"finding(s)"
    )


def log_report(report: AlignmentQualityReport, *, context: str = "") -> None:
    """Logs :func:`format_summary` at INFO unconditionally (this is what
    guarantees "render.log contains an alignment-quality summary on every
    run"), then one WARNING/ERROR line per finding at its severity. Never
    raises -- pair with :func:`raise_if_blocking` for refusal."""
    prefix = f"{context}: " if context else ""
    logger.info("%s%s", prefix, format_summary(report))
    for finding in report.findings:
        level = logging.ERROR if finding.severity is Severity.CRITICAL else logging.WARNING
        logger.log(level, "%s[%s] %s", prefix, finding.code, finding.message)


def raise_if_blocking(
    report: AlignmentQualityReport, *, strict: bool, threshold: Severity = Severity.CRITICAL
) -> None:
    """No-op unless ``strict`` is True and ``report`` has a finding at/above
    ``threshold``. Intended use: ``raise_if_blocking(report,
    strict=cfg.strict_alignment)``. Raises :class:`AlignmentQualityError`
    (never calls ``sys.exit`` -- that decision belongs to the caller, e.g.
    cli.py)."""
    if not strict:
        return
    blocking = report.at_least(threshold)
    if blocking:
        logger.error("Refusing to continue: %s", format_summary(report))
        raise AlignmentQualityError(report, threshold=threshold)
