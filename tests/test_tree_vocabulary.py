"""Guard on the words that may appear in this repository's files.

Some words belong to other, private work and have no business here. This test
fails when one of them turns up in a file, so that it is noticed while the file
is being written and not after it has been published.

The words themselves are not listed. What is stored is a salted SHA-256 digest
of each lower-cased word form, and the check goes the other way round: every
word in the tree is digested and looked up. A failure names the file and the
line and never the word; open the line to see it.

How text becomes words:

* A word is an unbroken run of letters. Digits, underscores, hyphens and all
  other punctuation separate words, so ``some_name2`` is ``some`` and ``name``,
  and each part of a hyphenated compound is checked by itself. Parts are never
  joined back together.
* A run with capitals inside it is checked whole and also in its camel-case
  parts, so ``someName`` is ``somename``, ``some`` and ``name``.
* Only whole words match. A longer word that merely contains a stored one does
  not, and a plural counts only if it is stored as a form of its own.

Scanned: every tracked file, plus every untracked file git does not ignore, and
their paths. Binary files are skipped, apart from their paths.

If this fails on a line you wrote, reword the line. If you believe the word is
an honest use, ask the maintainer; do not take a digest out to get past it.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import unicodedata
from collections.abc import Iterator
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

_SALT = "a409989944ef9d0cfdedaac84d1b0042"

_STORED = frozenset(
    {
        "14bba7d57ec813a0bf3cde6fba2c2bb4e0a64eff96824a8df440434fdac06350",
        "46ce1f9aea346a774360e9c737c83f4856379b47cf163d262705eb6bf8e7b0c9",
        "4c33de8002286170893c1a3d05d32e88748c51091cab8b0731190651b1c3ccf1",
        "53049f1bd7e7dedac6261d1339a5262d43b326d5a9a884cf463b109b5e04d873",
        "600692c8c255ffa23b3b48b6a9ad3f7b59f9221e485fddd96a7e9d28cc7cce6a",
        "61b88a22c4452cc497faa0dc21dd5139feff6973865b8d02cb734a667a53f4d9",
        "70017a91e568183aca13b251435b30a9aca14f32ece461af5f40815a4c9b851b",
        "7e9fe15abc51113d274292006550e083522e3a537d83875c7a3a498a70d4d09b",
        "8861b8b6ef6aa2111862ec4c39baee4b0b341f6b339c7da356c1e89253839b95",
        "a318be32307d4f2b83344392399a8b1369479bee5c71ff21f8f54644c8eca466",
        "af37b7dc14ff8bd411177edfed1cd8a54555363efb4ccfe3b62f24fc0e5a6291",
        "b14907eae7ceb71b92f8377156d3ca66dfcb77a0737e6e297ae607b2564f4494",
        "c0107a1a85c8d18291bec56d74e168f87aff9691bc5cf4dce165482f529a9ccd",
    }
)

_LETTERS = re.compile(r"[^\W\d_]+")
_CAMEL_PARTS = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+")
_WITHHELD = "<name withheld>"


def _digest(word: str) -> str:
    return hashlib.sha256((_SALT + word.lower()).encode()).hexdigest()


def _words(text: str) -> Iterator[str]:
    """Every word in ``text``, lower-cased, as the module docstring defines one."""
    # Composed first, so that an accent stored as a separate character does not
    # cut one word into two.
    for run in _LETTERS.findall(unicodedata.normalize("NFC", text)):
        yield run.lower()
        if not (run.islower() or run.isupper()):
            for part in _CAMEL_PARTS.findall(run):
                yield part.lower()


class _Matcher:
    """Looks words up in a set of digests, hashing each distinct word once."""

    def __init__(self, stored: frozenset[str]) -> None:
        self._stored = stored
        self._seen: dict[str, bool] = {}

    def __call__(self, text: str) -> bool:
        return any([self._is_stored(word) for word in set(_words(text))])

    def _is_stored(self, word: str) -> bool:
        if word not in self._seen:
            self._seen[word] = _digest(word) in self._stored
        return self._seen[word]


def _files(root: Path) -> list[str]:
    """Tracked files plus untracked ones git does not ignore."""
    # Git exports GIT_DIR and friends to its hooks. Inherited here, they would
    # point this at whichever repository the hook runs for, not at ``root``.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=root,
            env=env,
            capture_output=True,
            check=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        pytest.skip("git not available or not a git checkout")
    return sorted({p for p in os.fsdecode(out.stdout).split("\0") if p})


def _offences(root: Path, stored: frozenset[str]) -> list[str]:
    """``path:line`` for each line holding a stored word, and an entry for each
    path that holds one. A path component that matches is itself withheld."""
    matches = _Matcher(stored)
    found = []
    for name in _files(root):
        shown = "/".join(_WITHHELD if matches(part) else part for part in name.split("/"))
        if matches(name):
            found.append(f"{shown}: the path itself")
        path = root / name
        if path.is_symlink() or not path.is_file():
            continue  # deleted from the working tree, a link, or a submodule
        raw = path.read_bytes()
        if b"\0" in raw[:8192]:
            continue
        text = raw.decode("utf-8", errors="replace")
        if not matches(text):
            continue
        for number, line in enumerate(text.split("\n"), start=1):
            if matches(line):
                found.append(f"{shown}:{number}")
    return found


def test_no_file_uses_a_word_that_belongs_elsewhere():
    offences = _offences(REPO_ROOT, _STORED)
    if offences:
        # pytrace=False: a traceback could print the text being checked.
        pytest.fail(
            "a word that belongs to other, private work is used here (see this test "
            "file's docstring); reword each line:\n" + "\n".join(offences),
            pytrace=False,
        )


def test_the_scan_is_not_vacuous():
    files = _files(REPO_ROOT)
    assert len(files) > 100
    assert _STORED
    assert all(re.fullmatch(r"[0-9a-f]{64}", digest) for digest in _STORED)


def test_this_file_is_scanned_and_passes():
    me = Path(__file__).resolve()
    assert me.relative_to(REPO_ROOT).as_posix() in _files(REPO_ROOT)
    assert not _Matcher(_STORED)(me.read_text(encoding="utf-8"))


# The rest use an invented word, digested here, so none of the stored ones is needed.
_INVENTED = "quillober"


@pytest.mark.parametrize(
    "text",
    [
        "quillober",
        "A Quillober, then.",
        "QUILLOBER",
        "quillober_size = 3",
        "quillober1024.png",
        "half-quillober",
        "quillober-half",
        "makeQuilloberNow",
        "HTTPQuillober",
        "path/to/quillober/file",
    ],
)
def test_a_stored_word_is_caught(text):
    assert _Matcher(frozenset({_digest(_INVENTED)}))(text)


@pytest.mark.parametrize(
    "text",
    [
        "quillobers",  # a form nobody stored
        "quilloberish",
        "unquillober",
        "quill-ober",  # parts are never joined
        "quillobe",
        "quillobe\u0301r",  # one accented word, a different one
        "quillober\u0301s",
        "an ordinary sentence about cameras, lyrics and light",
        "",
    ],
)
def test_a_near_miss_is_not_caught(text):
    assert not _Matcher(frozenset({_digest(_INVENTED)}))(text)


def test_the_scan_reports_places_and_never_the_word(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    try:
        subprocess.run(["git", "init", "-q"], cwd=tmp_path, env=env, check=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        pytest.skip("git not available")
    (tmp_path / ".gitignore").write_text("ignored.txt\n")
    (tmp_path / "ignored.txt").write_text("quillober\n")
    (tmp_path / "clean.txt").write_text("nothing here\n")
    (tmp_path / "blob.bin").write_bytes(b"\0quillober\n")
    (tmp_path / "tracked.txt").write_text("one\ntwo\na Quillober\nfour\n")
    subprocess.run(["git", "add", "tracked.txt"], cwd=tmp_path, env=env, check=True, timeout=30)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "new.md").write_text("quillober\n")  # untracked
    (tmp_path / "docs" / "quillober.md").write_text("fine\nquillober\n")

    offences = _offences(tmp_path, frozenset({_digest(_INVENTED)}))

    assert sorted(offences) == [
        "docs/<name withheld>: the path itself",
        "docs/<name withheld>:2",
        "docs/new.md:1",
        "tracked.txt:3",
    ]
