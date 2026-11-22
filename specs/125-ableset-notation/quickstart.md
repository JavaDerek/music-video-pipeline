# Validation guide

Use Linux and the existing development environment. Install the dev extra using
the project's normal dependency workflow, including Hypothesis for property tests.

```bash
.venv/bin/python -m pytest tests/test_ableset.py --no-cov
.venv/bin/python -m pytest -m 'not integration'
.venv/bin/ruff check music_video_maker/ableset.py tests/test_ableset.py
```

Example library flow: parse a string with `parse_locator('>> Chorus +LOOP:4')`.
To structure a set, pass existing Markers to `structure_locators` with explicit
end_time. A dotted song remains in `.songs`; controls live in `.controls`;
`tagged_spans` returns authored section times without interpreting playback.

Expected: documentation-derived fixtures pass except the deliberately preserved
ClyphX compatibility case in answered Q125-1. The three-song fixture includes a dotted
song, a stop, an ignored point, a gap and a song-end marker. Tests also prove
`+END` and transitions preserve trailing arrangement sections.
