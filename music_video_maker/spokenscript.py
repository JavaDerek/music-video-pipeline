"""Guardrails for a dialogue-led video: the script is data; bad scripts are refused before GPU time.

A *spoken script* is a cast plus an ordered list of single-speaker shots. Each
shot carries the line (spoken by a separate voice track, never by the video
model), how that line is delivered, who is in frame and in what posture. It is
the speech-led sibling of ``shot_plan.toml``: authored once, reviewed by a
human, committed as data. Authoring-time only -- nothing in the render path
imports it except ``spokenrender``, and it imports nothing that renders
(``prompting``, which it takes one sentence from, only composes strings).

**General form: every property a first full render got wrong must have a
field and a refusal, because the failure is only visible after the GPU hours
are spent.** A first end-to-end render of a hand-written 19-clip dialogue piece
(about eight GPU-hours, every clip two to four people at once) failed in six
ways, each reproducible from the script text alone:

* **Two speakers in one generated clip** -- one character's line came out of
  another's face. The model binds a voice to a face by guessing when several
  faces share a clip. A shot has exactly one ``speaker``, who must be in frame,
  and a line spoken by anyone else is another shot.
* **Delivery written as prose** ("flat", "annoyed", "hopeful") -- the same
  intonation on most lines and comedy that did not land. Prose adjectives are
  not a channel any speech stage reads. ``delivery`` is a closed vocabulary
  (pace, pitch, volume, plus a pause before the line) that a synthesis stage can
  act on and a linter can compare: identical delivery on adjacent speakers, or
  one delivery across most of a script, is reported.
* **A garment never stated** -- a modern button-down on a period cast. The
  portrait prompt said "tunic" in places and nothing anywhere said "no
  buttons". With an ``era`` set, every cast member states a ``garment`` and a
  list of terms that cannot exist in that era is refused wherever it appears:
  the cast, and the prose of every shot.
* **Posture never stated** -- people stood, sat, stood and sat between cuts,
  because a model re-decides posture for every clip it is not told about. Every
  character in frame carries a ``posture`` from a closed list, and a change
  from one shot to the next must be marked by the later shot's ``transition``.
* **A person in prose who is not in the frame list** -- someone walked into a
  scene they were never cast in, because the sentence named them and the shot
  did not. A cast member named in a shot's prose must be in that shot's
  ``characters``; a shot with a crowd is warned.
* **Prompt scaffolding spoken aloud** -- "Scene, 12 seconds:" and "use it
  exactly for his lines" were read out as dialogue. Any label or instruction
  placed ahead of the description is text the model may say. The prompt this
  module composes contains description only and never a line of dialogue, and
  :func:`lint_generation_prompt` refuses the two measured patterns so a future
  composer cannot reintroduce them.

A second render fixed those and failed in a seventh way, which is the reason for
*setups*:

* **Every return to an angle was a new place.** The piece cut back and forth between a few
  angles, and each shot, rendered alone from a portrait and a prompt, invented its own
  hillside, its own neighbours and its own posture -- a viewer read every cut as the camera
  jumping somewhere new. One still per camera ``[setup.<key>]``, anchored at each shot's
  first frame, fixed it at a measured margin (``setupmatch``). Started from its still, a
  speaker's camera then pulled back through the shot until the mouth was too small to read;
  a setup a speaker uses therefore states its ``framing``, which the render composes into every
  shot on it, and with it no shot pulled back. So every shot names its
  ``setup``; the setup lists who is on its still and in what posture, and a shot may not put
  anyone in frame, or in a posture, that its still contradicts. A setup with no ``still``
  is a warning while authoring and an error with ``for_render=True``.

Two further rules are arithmetic, not lessons: the quoted speech must fit the
shot (words over the pace's words-per-second, minus the pause), and dialogue
quoted inside a shot's prose is refused because the line belongs on the voice
track -- prose that quotes speech invites the model to speak it itself.

What this module deliberately does not do: judge whether a delivery is funny,
check the *rendered* portraits for anachronism (that needs a vision model; the
check here is on the text that produced them), or decide which synthesis engine
speaks the lines. A finding is ``error`` (refuse) or ``warning`` (report); only
errors raise from :func:`require_clean`. Every vocabulary below is the smallest
set the measured failures needed, and is a starting point, not a standard.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from music_video_maker.prompting import wordless_clause

PACES = ("slow", "measured", "normal", "brisk", "fast")
PITCHES = ("low", "mid", "high")
VOLUMES = ("whisper", "soft", "normal", "loud")
POSTURES = ("standing", "seated", "kneeling", "walking", "lying", "crouching")
# How close a setup's camera is: the render path's own ordinal (``prompting.FRAMING_LEVELS``, #97),
# restated here as the script's own vocabulary; a test pins the two equal.
FRAMINGS = ("face", "close", "medium", "wide")

# Spoken words per second at each pace, as measured (#122): 68 lines of one dialogue piece from
# the baseline synthesis engine, 546 words in 261.6 s (2.09 overall). The guesses these replaced
# (normal 2.6, brisk 3.1) were 20-30% fast, so every `line-too-long` sum and every author's sense
# of a runtime was too. Not monotonic, and that is the measurement: the engine barely separates
# "normal" from "brisk", and "measured" came out faster than both (13 lines). A script states its
# own engine's rates with `[script] pace_wps`; `--lines DIR` measures them from finished lines.
WORDS_PER_SECOND = {"slow": 1.64, "measured": 2.39, "normal": 2.01, "brisk": 2.14, "fast": 2.95}

# What the cut keeps after a line's last word. spokenrender reads it from the script; it is
# defined here because this module imports nothing that renders.
DEFAULT_TAIL_SECONDS = 0.5

# An ambience bed sits well under dialogue; -24 dB relative to the bed's own level is a common
# starting point for room tone, not a measurement from this project.
DEFAULT_AMBIENCE_DB = -24.0

MAX_VISIBLE = 4
FLAT_SHARE = 0.6
FLAT_MIN_LINES = 5

# Terms that cannot exist in the named era. Deliberately short and unambiguous: a
# lint that forbids ordinary words gets disabled. Whole-word matches only.
ERA_BANNED: dict[str, tuple[str, ...]] = {
    "pre-industrial": (
        "button", "buttons", "buttoned", "button-down", "button-up", "collar", "collared",
        "shirt", "t-shirt", "polo", "henley", "jeans", "denim", "zipper", "velcro",
        "sneakers", "sunglasses", "wristwatch", "hoodie", "blazer", "necktie", "lapel",
        "placket", "toggle", "toggles", "snaps",
    ),
}

# What a portrait prompt must say, per era, beyond naming the garment. A second render's
# portraits came out with real buttons on a placket although the prompt said "tunic": an
# image model fills an unstated opening with the commonest one, so the opening is stated
# and the alternatives are named.
ERA_PORTRAIT_LOCK: dict[str, str] = {
    "pre-industrial": (
        "Simple hand-woven period clothing, a pullover tunic with a plain round neckline and NO "
        "front opening: no slit, no placket, no buttons, no toggles, no collar, no modern clothing."
    ),
}

_OPENING_WORDS = re.compile(r"\b(?:neck|neckline|hood|wrap|wrapped|robe|cloak)\b", re.I)

# What a shot with no line should not say (#73, #74): the mouth by name, or speech denied.
_SILENT_NAMES_SPEECH = re.compile(
    r"(?<![\w-])(?:mouth|lips?)(?![\w-])"
    r"|(?:\b(?:not|never|without)|n['’]t)\s+(?:speak(?:s|ing)?|talk(?:s|ing)?|say(?:s|ing)?)\b"
    r"|\b(?:say(?:s|ing)?|speak(?:s|ing)?)\s+nothing\b",
    re.I,
)

_QUOTED = re.compile(r"[\"“][^\"”]{3,}[\"”]")

# Scaffolding measured to be read aloud by the video model (see module docstring).
_SCAFFOLD_PATTERNS = (
    (re.compile(r"\b\d+(?:\.\d+)?\s*seconds?\s*:", re.I), "a duration label ('N seconds:')"),
    (
        re.compile(r"^\s*(?:scene|shot|clip)\b[^.:\n]{0,24}:", re.I | re.M),
        "a 'Scene:'/'Shot:' label",
    ),
    (
        re.compile(
            r"\buse\s+(?:it|this|that|the\s+(?:voice|audio|reference))\b[^.]*\bexactly\b", re.I
        ),
        "an instruction to use the audio 'exactly'",
    ),
)


class SpokenScriptError(ValueError):
    """The script could not be loaded, or has errors (see ``findings``)."""

    def __init__(self, message: str, findings: tuple[Finding, ...] = ()) -> None:
        super().__init__(message)
        self.findings = findings


@dataclass(frozen=True)
class Finding:
    rule: str
    shot_id: str | None
    severity: str  # "error" | "warning"
    message: str


@dataclass(frozen=True)
class Delivery:
    pace: str
    pitch: str
    volume: str
    pause_before: float = 0.0

    @property
    def signature(self) -> tuple[str, str, str]:
        return (self.pace, self.pitch, self.volume)


@dataclass(frozen=True)
class CastMember:
    key: str
    name: str
    appearance: str
    voice: str
    garment: str = ""
    tts_voice: str = ""      # synthesis voice id; must differ between speaking characters
    wardrobe_lock: str = ""  # overrides the era's portrait lock for this one character
    portrait: str = ""       # reference image path, relative to the script file


@dataclass(frozen=True)
class Setup:
    """One camera setup: the still every shot on it starts from, and what that still shows."""

    key: str
    characters: tuple[str, ...]
    posture: dict[str, str] = field(default_factory=dict)
    still: str = ""  # path, relative to the script file; absent while authoring
    framing: str = ""  # one of FRAMINGS; required when a speaker uses the setup


@dataclass(frozen=True)
class Shot:
    id: str
    seconds: float
    characters: tuple[str, ...]
    text: str
    posture: dict[str, str] = field(default_factory=dict)
    speaker: str | None = None
    line: str | None = None
    delivery: Delivery | None = None
    transition: str = ""
    setup: str | None = None


@dataclass(frozen=True)
class Script:
    cast: dict[str, CastMember]
    shots: tuple[Shot, ...]
    style: str = ""
    era: str | None = None
    banned_terms: tuple[str, ...] = ()
    setups: dict[str, Setup] = field(default_factory=dict)
    source_dir: Path | None = None  # the script file's directory; still paths resolve against it
    pace_wps: dict[str, float] = field(default_factory=lambda: dict(WORDS_PER_SECOND))
    tail_seconds: float = DEFAULT_TAIL_SECONDS
    target_seconds: float | None = None   # the cut's intended length, checked before rendering
    ambience: str = ""                     # room tone looped under the lines (#119), beside script
    ambience_db: float = DEFAULT_AMBIENCE_DB
    loudness_lufs: float | None = None     # the finished cut's integrated loudness target


# --------------------------------------------------------------------- loading
_SCRIPT_KEYS = {"era", "style", "banned_terms", "pace_wps", "tail_seconds", "target_seconds",
                "ambience", "ambience_db", "loudness_lufs"}
_CAST_KEYS = {"name", "garment", "appearance", "voice", "tts_voice", "wardrobe_lock", "portrait"}
_SHOT_KEYS = {
    "id", "seconds", "characters", "speaker", "line", "text", "posture", "transition", "delivery",
    "setup",
}
_SETUP_KEYS = {"characters", "posture", "still", "framing"}
_DELIVERY_KEYS = {"pace", "pitch", "volume", "pause_before"}


def _unknown(where: str, got: Iterable[str], allowed: set[str]) -> None:
    extra = sorted(set(got) - allowed)
    if extra:
        raise SpokenScriptError(f"{where}: unknown key(s) {extra} (allowed: {sorted(allowed)})")


def _choice(where: str, what: str, value: Any, allowed: tuple[str, ...]) -> str:
    if value not in allowed:
        raise SpokenScriptError(f"{where}: {what} {value!r} is not one of {list(allowed)}")
    return value


def _parse_delivery(where: str, raw: dict[str, Any]) -> Delivery:
    _unknown(f"{where} delivery", raw, _DELIVERY_KEYS)
    for key in ("pace", "pitch", "volume"):
        if key not in raw:
            raise SpokenScriptError(f"{where}: delivery needs {key}")
    return Delivery(
        pace=_choice(where, "delivery.pace", raw["pace"], PACES),
        pitch=_choice(where, "delivery.pitch", raw["pitch"], PITCHES),
        volume=_choice(where, "delivery.volume", raw["volume"], VOLUMES),
        pause_before=float(raw.get("pause_before", 0.0)),
    )


def load_script_text(text: str, source: str = "<script>") -> Script:
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise SpokenScriptError(f"{source}: not valid TOML: {exc}") from exc
    return _build(raw)


def load_script(path: str | Path) -> Script:
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SpokenScriptError(f"{path}: cannot read: {exc}") from exc
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise SpokenScriptError(f"{path}: not valid TOML: {exc}") from exc
    return _build(raw, path.resolve().parent)


def _positive(where: str, value: Any, *, zero_ok: bool = False) -> float:
    ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    if not ok or not (value >= 0 if zero_ok else value > 0):
        raise SpokenScriptError(f"{where} must be a positive number, got {value!r}")
    return float(value)


def _number(where: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SpokenScriptError(f"{where} must be a number, got {value!r}")
    return float(value)


def _pace_table(raw: Any) -> dict[str, float]:
    if not isinstance(raw, dict):
        raise SpokenScriptError("[script] pace_wps must be a table of pace = words per second")
    _unknown("[script] pace_wps", raw, set(PACES))
    return {**WORDS_PER_SECOND,
            **{k: _positive(f"[script] pace_wps.{k}", v) for k, v in raw.items()}}


def _build(raw: dict[str, Any], source_dir: Path | None = None) -> Script:
    head = raw.get("script", {})
    _unknown("[script]", head, _SCRIPT_KEYS)
    cast: dict[str, CastMember] = {}
    for key, c in raw.get("cast", {}).items():
        _unknown(f"[cast.{key}]", c, _CAST_KEYS)
        cast[key] = CastMember(
            key=key,
            name=c.get("name", key),
            appearance=c.get("appearance", ""),
            voice=c.get("voice", ""),
            garment=c.get("garment", ""),
            tts_voice=c.get("tts_voice", ""),
            wardrobe_lock=c.get("wardrobe_lock", ""),
            portrait=c.get("portrait", ""),
        )
    setups: dict[str, Setup] = {}
    for key, s in raw.get("setup", {}).items():
        _unknown(f"[setup.{key}]", s, _SETUP_KEYS)
        setups[key] = Setup(
            key=key,
            characters=tuple(s.get("characters", ())),
            posture={
                who: _choice(f"[setup.{key}]", f"posture for {who!r}", p, POSTURES)
                for who, p in s.get("posture", {}).items()
            },
            still=s.get("still", ""),
            framing=_choice(f"[setup.{key}]", "framing", s["framing"], FRAMINGS)
            if "framing" in s else "",
        )
    shots: list[Shot] = []
    seen: set[str] = set()
    for i, s in enumerate(raw.get("shot", []), 1):
        sid = s.get("id")
        if not sid:
            raise SpokenScriptError(f"shot #{i}: missing id")
        if sid in seen:
            raise SpokenScriptError(f"shot {sid}: duplicate id")
        seen.add(sid)
        _unknown(f"shot {sid}", s, _SHOT_KEYS)
        posture = {
            who: _choice(f"shot {sid}", f"posture for {who!r}", p, POSTURES)
            for who, p in s.get("posture", {}).items()
        }
        delivery = _parse_delivery(f"shot {sid}", s["delivery"]) if "delivery" in s else None
        shots.append(
            Shot(
                id=sid,
                seconds=float(s.get("seconds", 0)),
                characters=tuple(s.get("characters", ())),
                text=s.get("text", ""),
                posture=posture,
                speaker=s.get("speaker"),
                line=s.get("line"),
                delivery=delivery,
                transition=s.get("transition", ""),
                setup=s.get("setup"),
            )
        )
    return Script(
        cast=cast,
        shots=tuple(shots),
        style=head.get("style", ""),
        era=head.get("era"),
        banned_terms=tuple(head.get("banned_terms", ())),
        setups=setups,
        source_dir=source_dir,
        pace_wps=_pace_table(head.get("pace_wps", {})),
        tail_seconds=_positive("[script] tail_seconds",
                               head.get("tail_seconds", DEFAULT_TAIL_SECONDS), zero_ok=True),
        target_seconds=(_positive("[script] target_seconds", head["target_seconds"])
                        if "target_seconds" in head else None),
        ambience=str(head.get("ambience", "")),
        ambience_db=_number("[script] ambience_db", head.get("ambience_db", DEFAULT_AMBIENCE_DB)),
        loudness_lufs=(_number("[script] loudness_lufs", head["loudness_lufs"])
                       if "loudness_lufs" in head else None),
    )


# --------------------------------------------------------------------- linting
def _word_re(term: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![\w-]){re.escape(term)}(?![\w-])", re.I)


def _banned_for(script: Script) -> tuple[str, ...]:
    return tuple(ERA_BANNED.get(script.era or "", ())) + script.banned_terms


def _beside_script(script: Script, path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() or script.source_dir is None else script.source_dir / p


def setup_still_path(script: Script, setup: Setup) -> Path:
    """Where ``setup``'s still lives: relative to the script file (or as written, from text)."""
    return _beside_script(script, setup.still)


def ambience_path(script: Script) -> Path | None:
    """The ambience bed's file, resolved beside the script, or ``None`` when there is none."""
    return _beside_script(script, script.ambience) if script.ambience else None


def cast_portrait_path(script: Script, member: CastMember) -> Path:
    """Where ``member``'s reference image lives, resolved the same way as a still."""
    return _beside_script(script, member.portrait)


def lint_script(script: Script, *, for_render: bool = False) -> list[Finding]:
    """Every finding for ``script``. ``for_render`` adds the checks that need the setups' stills
    to exist on disk, which an authored script legitimately lacks until they are made."""
    out: list[Finding] = []

    def add(rule: str, shot: Shot | None, severity: str, message: str) -> None:
        out.append(Finding(rule, shot.id if shot else None, severity, message))

    if script.era and script.era not in ERA_BANNED:
        add("era-unknown", None, "warning",
            f"era {script.era!r} has no built-in wardrobe list; only banned_terms apply "
            f"(known: {sorted(ERA_BANNED)})")

    banned = _banned_for(script)
    if script.era:
        for member in script.cast.values():
            if not member.garment:
                add("garment-missing", None, "error",
                    f"cast {member.key!r} states no garment; with era {script.era!r} every "
                    "character's clothing must be written down, or the model picks it")
    if script.era:
        for member in script.cast.values():
            if member.garment and not _OPENING_WORDS.search(member.garment):
                add("garment-opening-unstated", None, "warning",
                    f"cast {member.key!r}: the garment never states its neckline or opening; "
                    "an image model fills an unstated opening with the commonest one "
                    "(a buttoned placket)")
    voiced = {k: m.tts_voice.strip().lower() for k, m in script.cast.items() if m.tts_voice.strip()}
    if voiced:
        owners: dict[str, str] = {}
        for key, voice in voiced.items():
            if voice in owners:
                add("voice-shared", None, "error",
                    f"cast {owners[voice]!r} and {key!r} share synthesis voice {voice!r}; "
                    "every speaking character needs a voice of their own or the cast "
                    "sounds like one person")
            owners.setdefault(voice, key)
        for shot in script.shots:
            if shot.speaker and shot.speaker in script.cast and shot.speaker not in voiced:
                add("voice-missing", shot, "warning",
                    f"{shot.speaker!r} speaks but has no tts_voice while other characters do")
                break
    for member in script.cast.values():
        for term in banned:
            if _word_re(term).search(f"{member.garment} {member.appearance}"):
                add("wardrobe-term", None, "error",
                    f"cast {member.key!r}: {term!r} does not belong in era {script.era!r}")

    last_posture: dict[str, str] = {}
    spoken: list[Shot] = []
    for shot in script.shots:
        for who in shot.characters:
            if who not in script.cast:
                add("unknown-character", shot, "error", f"{who!r} is not in the cast")
        if shot.speaker is not None and shot.speaker not in shot.characters:
            add("speaker-in-shot", shot, "error",
                f"speaker {shot.speaker!r} must be in this shot's characters")
        if (shot.speaker is None) != (shot.line is None):
            add("speaker-line-pair", shot, "error", "speaker and line must be given together")
        if _QUOTED.search(shot.text):
            add("dialogue-in-prose", shot, "error",
                "quoted speech in the shot text; put the words in `line` (the voice track), "
                "or the video model will speak them itself")
        if shot.characters and shot.line is None and _SILENT_NAMES_SPEECH.search(shot.text):
            add("silent-shot-names-speech", shot, "warning",
                "a shot with no line names the mouth or denies speech; say what the person is "
                "doing instead. The model has no negative channel (#73), and naming facial "
                "anatomy draws the camera and the motion to it (#74)")
        for term in banned:
            if _word_re(term).search(shot.text):
                add("wardrobe-term", shot, "error",
                    f"{term!r} in shot text does not belong in era {script.era!r}")
        for key, member in script.cast.items():
            if key in shot.characters:
                continue
            if _word_re(member.name).search(shot.text) or _word_re(key).search(shot.text):
                add("unlisted-character-in-text", shot, "error",
                    f"{member.name!r} is named in the prose but not in this shot's characters; "
                    "list them (with a posture) or stop naming them")
        if len(shot.characters) > MAX_VISIBLE:
            add("too-many-visible", shot, "warning",
                f"{len(shot.characters)} characters in one shot (> {MAX_VISIBLE}); "
                "faces, voices and postures blur with a crowd")
        for who in shot.characters:
            if who not in shot.posture:
                add("posture-missing", shot, "error", f"{who!r} is in frame with no posture")
                continue
            before = last_posture.get(who)
            if before and before != shot.posture[who] and not shot.transition:
                add("posture-change-unmarked", shot, "error",
                    f"{who!r} goes {before} -> {shot.posture[who]} with no `transition` "
                    "saying how; an unexplained change reads as a continuity error")
            last_posture[who] = shot.posture[who]
        if shot.line is not None:
            spoken.append(shot)
            if shot.delivery is None:
                add("delivery-missing", shot, "error",
                    "a spoken line needs delivery (pace, pitch, volume); prose adjectives are "
                    "not read by anything")
            else:
                words = _count_words(shot.line)
                needed = words / script.pace_wps[shot.delivery.pace]
                available = shot.seconds - shot.delivery.pause_before
                if needed > available:
                    add("line-too-long", shot, "error",
                        f"{words} words at pace {shot.delivery.pace!r} need ~{needed:.1f}s but the "
                        f"shot has {available:.1f}s after its pause")

    out.extend(_delivery_variety(spoken))
    out.extend(_lint_setups(script, for_render))
    if script.target_seconds is not None:
        runtime = estimated_runtime(script)
        if runtime > script.target_seconds:
            out.append(Finding("runtime-over-target", None, "warning",
                               f"the cut runs ~{runtime:.1f}s at this script's pace table, "
                               f"against a target of {script.target_seconds:.1f}s; tighten "
                               "pauses, tails or silent beats before rendering (#122)"))
    return out


# --------------------------------------------------------------------- pacing (#122)
def _count_words(line: str) -> int:
    return len(re.findall(r"[\w']+", line))


def _shot_pause(shot: Shot) -> float:
    return shot.delivery.pause_before if shot.delivery else 0.0


def estimated_runtime(script: Script) -> float:
    """The cut's length as written: each line at its pace plus the tail and its pause, and each
    silent shot's own ``seconds``. Knowable before any line is synthesized."""
    total = 0.0
    for shot in script.shots:
        if shot.line is not None and shot.delivery is not None:
            total += _count_words(shot.line) / script.pace_wps[shot.delivery.pace]
            total += script.tail_seconds
        else:
            total += shot.seconds
        total += _shot_pause(shot)
    return total


@dataclass(frozen=True)
class PaceMeasurement:
    by_pace: dict[str, float]     # words per second, over the lines found at each pace
    lines: dict[str, int]         # how many lines each rate is measured over
    overall: float
    runtime: float                # the cut from the finished lines: line + tail + pause, silences
    missing: tuple[str, ...]      # spoken shots with no <id>.wav


def _wav_seconds(path: Path) -> float:
    import wave

    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def measure_pace(script: Script, lines_dir: Path) -> PaceMeasurement:
    """Words per second per pace from the finished lines (``<lines_dir>/<shot id>.wav``): the
    closed loop the pace table was missing. A line's whole file counts as its duration, as it
    does in the cut (leading silence was measured at 9 ms mean on the baseline engine)."""
    words: dict[str, int] = {}
    secs: dict[str, float] = {}
    count: dict[str, int] = {}
    missing: list[str] = []
    runtime = 0.0
    for shot in script.shots:
        runtime += _shot_pause(shot)
        if shot.line is None or shot.delivery is None:
            runtime += shot.seconds
            continue
        wav = Path(lines_dir) / f"{shot.id}.wav"
        if not wav.is_file():
            missing.append(shot.id)
            continue
        d = _wav_seconds(wav)
        pace = shot.delivery.pace
        words[pace] = words.get(pace, 0) + _count_words(shot.line)
        secs[pace] = secs.get(pace, 0.0) + d
        count[pace] = count.get(pace, 0) + 1
        runtime += d + script.tail_seconds
    by_pace = {p: words[p] / secs[p] for p in PACES if p in words and secs[p] > 0}
    total = sum(secs.values())
    return PaceMeasurement(by_pace, {p: count[p] for p in PACES if p in count},
                           sum(words.values()) / total if total else 0.0, runtime,
                           tuple(missing))


def format_pace(m: PaceMeasurement, script: Script) -> str:
    rows = [f"  {p:9} {m.by_pace[p]:.2f} wps over {m.lines[p]} line(s); table says "
            f"{script.pace_wps[p]:.2f}" for p in m.by_pace]
    table = ", ".join(f"{p} = {m.by_pace[p]:.2f}" for p in m.by_pace)
    out = ["measured pace:", *rows, f"  overall   {m.overall:.2f} wps",
           f"paste into [script]: pace_wps = {{ {table} }}"]
    target = (f" against target {script.target_seconds:.1f} s"
              if script.target_seconds is not None else "")
    out.append(f"runtime {m.runtime:.1f} s{target} (lines + {script.tail_seconds:g} s tails + "
               "pauses + silent shots)")
    if m.missing:
        out.append(f"no finished line for: {', '.join(m.missing)}")
    return "\n".join(out) + "\n"


def _lint_setups(script: Script, for_render: bool) -> list[Finding]:
    found: list[Finding] = []

    def add(rule: str, shot_id: str | None, severity: str, message: str) -> None:
        found.append(Finding(rule, shot_id, severity, message))

    for setup in script.setups.values():
        for who in setup.characters:
            if who not in script.cast:
                add("unknown-character", None, "error",
                    f"setup {setup.key!r}: {who!r} is not in the cast")
        if not setup.still:
            add("setup-still-missing", None, "error" if for_render else "warning",
                f"setup {setup.key!r} has no still; every shot on it needs one to start from")
        elif for_render and not setup_still_path(script, setup).is_file():
            add("setup-still-missing", None, "error",
                f"setup {setup.key!r}: still {setup_still_path(script, setup)} does not exist")
    amb = ambience_path(script)
    if for_render and amb is not None and not amb.is_file():
        add("ambience-missing", None, "error", f"[script] ambience {amb} does not exist")
    used: set[str] = set()
    for shot in script.shots:
        if shot.setup is None:
            add("setup-missing", shot.id, "error",
                "no `setup`; a shot rendered without its setup's still invents its own "
                "background, and a cut back to the angle reads as a jump")
            continue
        setup = script.setups.get(shot.setup)
        if setup is None:
            add("unknown-setup", shot.id, "error",
                f"setup {shot.setup!r} is not declared (known: {sorted(script.setups)})")
            continue
        used.add(setup.key)
        if shot.speaker and shot.speaker not in setup.characters:
            add("setup-speaker-unframed", shot.id, "error",
                f"speaker {shot.speaker!r} is not on setup {setup.key!r}'s still; the still is "
                "the shot's first frame, so the speaker's face must be in it")
        for who in shot.characters:
            if who not in setup.characters:
                add("setup-character-not-on-still", shot.id, "error",
                    f"{who!r} is in this shot but not on setup {setup.key!r}'s still; give them "
                    "a setup that shows them, or take them out of the shot")
            elif who in setup.posture and who in shot.posture \
                    and shot.posture[who] != setup.posture[who]:
                add("setup-posture-mismatch", shot.id, "error",
                    f"{who!r} is {shot.posture[who]} here but {setup.posture[who]} on setup "
                    f"{setup.key!r}'s still; the still decides, so this needs another setup")
    for key in sorted(set(script.setups) - used):
        add("setup-unused", None, "warning", f"setup {key!r} is declared but no shot uses it")
    spoken_on = {s.setup for s in script.shots if s.speaker and s.setup in script.setups}
    for key in sorted(spoken_on):
        setup = script.setups[key]
        if not setup.framing:
            add("setup-framing-missing", None, "error",
                f"setup {key!r} carries a speaker but states no framing; started from its still, "
                "a speaker's camera pulled back until the mouth was too small to read "
                f"(one of {list(FRAMINGS)})")
        elif setup.framing == "wide":
            add("setup-framing-wide", None, "warning",
                f"setup {key!r} carries a speaker at framing 'wide'; a mouth that small does "
                "not read, whatever it does")
    in_frame = {who for shot in script.shots for who in shot.characters}
    for key, member in script.cast.items():
        if key not in in_frame:
            continue
        if not member.portrait:
            add("portrait-missing", None, "error" if for_render else "warning",
                f"cast {key!r} is in frame but has no portrait to render from")
        elif for_render and not cast_portrait_path(script, member).is_file():
            add("portrait-missing", None, "error",
                f"cast {key!r}: portrait {cast_portrait_path(script, member)} does not exist")
    return found


def _delivery_variety(spoken: list[Shot]) -> list[Finding]:
    found: list[Finding] = []
    timed = [s for s in spoken if s.delivery is not None]
    for prev, cur in zip(timed, timed[1:], strict=False):
        if prev.speaker != cur.speaker and prev.delivery.signature == cur.delivery.signature:  # type: ignore[union-attr]
            found.append(Finding("delivery-flat", cur.id, "warning",
                                 f"{prev.speaker!r} and {cur.speaker!r} are delivered identically "
                                 f"{cur.delivery.signature}; a comic exchange needs contrast"))  # type: ignore[union-attr]
    if len(timed) >= FLAT_MIN_LINES:
        counts: dict[tuple[str, str, str], int] = {}
        for s in timed:
            counts[s.delivery.signature] = counts.get(s.delivery.signature, 0) + 1  # type: ignore[union-attr]
        sig, n = max(counts.items(), key=lambda kv: kv[1])
        if n / len(timed) > FLAT_SHARE:
            found.append(Finding("delivery-flat", None, "warning",
                                 f"{n} of {len(timed)} lines share one delivery {sig}"))
    return found


def require_clean(findings: list[Finding]) -> None:
    errs = tuple(f for f in findings if f.severity == "error")
    if errs:
        listing = "; ".join(f"{f.rule} ({f.shot_id or 'script'}): {f.message}" for f in errs)
        raise SpokenScriptError(f"{len(errs)} error(s): {listing}", errs)


# ------------------------------------------------------------------ the prompt
def compose_generation_prompt(script: Script, shot: Shot) -> str:
    """Description only: who is in frame, in what posture and garment, and what happens.

    Never the shot's ``line`` (that is the voice track) and never a label or an
    instruction, because the video model reads aloud what it is given.

    A shot with people in frame and no line says they stay silent: left unsaid, the model
    decides what the mouth does.
    """
    return "".join(text for _, text in compose_generation_prompt_parts(script, shot))


def compose_generation_prompt_parts(script: Script, shot: Shot) -> tuple[tuple[str, str], ...]:
    """:func:`compose_generation_prompt` as ``(source, text)`` pieces that join to it exactly.

    ``source`` is ``"script"`` for words taken from the script's own fields and ``"renderer"``
    for what this package adds: the stay-silent sentence, and every separator, supplied word
    and full stop.
    """
    sentences: list[list[tuple[str, str]]] = []
    if script.style.strip():
        sentences.append([("script", script.style.strip())])
    if shot.characters and shot.line is None:
        sentences.append([("renderer", wordless_clause(len(shot.characters)) + ".")])
    for who in shot.characters:
        member = script.cast.get(who)
        if member is None:
            continue
        sentence = [("script", member.name)]
        for lead, words in ((", ", shot.posture.get(who, "")), (", in ", member.garment),
                            (", ", member.appearance)):
            if words:
                sentence += [("renderer", lead), ("script", words)]
        sentences.append([*sentence, ("renderer", ".")])
    if shot.text.strip():
        sentences.append([("script", shot.text.strip())])
    parts: list[tuple[str, str]] = []
    for i, sentence in enumerate(sentences):
        if i:
            parts.append(("renderer", " "))
        parts += sentence
    return tuple(part for part in parts if part[1])


def compose_portrait_prompt(script: Script, member: CastMember, view: str = "") -> str:
    """The still that a cast member's reference image is generated from.

    States the garment, the era's lock (or the character's own ``wardrobe_lock``) and the script's
    style, so a portrait cannot omit the wardrobe the script's linter checks the prose for.
    """
    lock = member.wardrobe_lock or ERA_PORTRAIT_LOCK.get(script.era or "", "")
    parts = [f"Portrait of {member.name}: {member.appearance}."]
    if member.garment:
        parts.append(f"Wearing {member.garment}.")
    if view.strip():
        parts.append(view.strip())
    if script.style.strip():
        parts.append(script.style.strip())
    if lock:
        parts.append(lock)
    parts.append("Photoreal, dignified, live-action film still.")
    return " ".join(parts)


def lint_generation_prompt(prompt: str) -> list[str]:
    """Problems with a prompt's wording; empty when it is description only."""
    return [
        f"prompt contains {label}"
        for pattern, label in _SCAFFOLD_PATTERNS
        if pattern.search(prompt)
    ]


# ------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    """``python -m music_video_maker.spokenscript [--for-render] [--lines DIR] s.toml``: exit 0
    clean, 1 errors, 2 unreadable. ``--for-render`` also requires every setup's still on disk;
    ``--lines`` measures the finished lines' pace and runtime (#122)."""
    import sys

    args = list(sys.argv[1:] if argv is None else argv)
    for_render = "--for-render" in args
    args = [a for a in args if a != "--for-render"]
    lines_dir = None
    if "--lines" in args:
        i = args.index("--lines")
        if i + 1 >= len(args):
            args = []
        else:
            lines_dir = Path(args[i + 1])
            del args[i:i + 2]
    if len(args) != 1:
        sys.stderr.write("usage: python -m music_video_maker.spokenscript [--for-render] "
                         "[--lines DIR] <script.toml>\n")
        return 2
    try:
        script = load_script(args[0])
    except SpokenScriptError as exc:
        sys.stderr.write(f"{exc}\n")
        return 2
    findings = lint_script(script, for_render=for_render)
    if lines_dir is not None:
        sys.stdout.write(format_pace(measure_pace(script, lines_dir), script))
    for f in findings:
        sys.stdout.write(f"{f.severity.upper():7} {f.rule} [{f.shot_id or 'script'}] {f.message}\n")
    errors = sum(1 for f in findings if f.severity == "error")
    if not findings:
        sys.stdout.write(f"clean: {len(script.shots)} shots, {len(script.cast)} cast\n")
    elif not errors:
        sys.stdout.write(f"{len(findings)} warning(s), no errors\n")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
