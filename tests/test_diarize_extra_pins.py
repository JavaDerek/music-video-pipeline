"""The ``[diarize]`` extra must cap the versions ``diarization.py`` was built for (#101).

First real run, 2026-12-08: an unpinned ``pip install -e ".[diarize]"`` resolved
pyannote.audio 4.x, which breaks the pipeline load three separate ways --
``Pipeline.from_pretrained`` no longer takes ``use_auth_token``, and loading
``pyannote/speaker-diarization-3.1`` under 4.x also fetches a component from a
*third* gated repo (``speaker-diarization-community-1``) the operator never
accepted. Backing pyannote down to 3.x then failed on the newer stack under it:
torchaudio >= 2.9 has no ``AudioMetaData``, huggingface_hub >= 1.0 has no
``use_auth_token``, and torch >= 2.6 refuses pyannote 3's pickled checkpoints
by default. The set that loaded and diarized a real song was pyannote.audio
3.4.0, torch / torchaudio 2.5.1, huggingface_hub 0.36.2.

Nothing in CI installs this extra (every test injects the diarizer behind a
seam), so nothing else would notice the caps going missing.
"""

from __future__ import annotations

import sys
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version

if sys.version_info >= (3, 11):
    import tomllib as _toml
else:  # pragma: no cover - exercised on 3.10 only
    import tomli as _toml

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"

# The upper bound each package must stay below, and a version that must still
# be allowed (the one measured working), so a cap cannot be tightened past it.
CAPS = {
    "pyannote.audio": ("4", "3.4.0"),
    "torch": ("2.6", "2.5.1"),
    "torchaudio": ("2.6", "2.5.1"),
    "huggingface-hub": ("1.0", "0.36.2"),
}


def _diarize_requirements() -> dict[str, Requirement]:
    extras = _toml.loads(PYPROJECT.read_text())["project"]["optional-dependencies"]
    reqs = [Requirement(r) for r in extras["diarize"]]
    return {r.name.lower().replace("_", "-"): r for r in reqs}


def test_every_capped_package_is_declared() -> None:
    declared = _diarize_requirements()
    missing = sorted(set(CAPS) - set(declared))
    assert not missing, f"[diarize] does not declare {missing}"


def test_caps_exclude_the_breaking_versions_and_allow_the_measured_ones() -> None:
    declared = _diarize_requirements()
    for name, (breaking, working) in CAPS.items():
        spec = declared[name].specifier
        assert Version(breaking) not in spec, f"{name} {spec} still admits {breaking}"
        assert Version(working) in spec, f"{name} {spec} refuses the measured {working}"
