# Validation

```bash
.venv/bin/python -m pytest tests/test_ableton.py tests/test_ableset.py --no-cov
.venv/bin/python -m pytest -m 'not integration'
.venv/bin/ruff check music_video_maker/ableton.py tests/test_ableton.py
```

Check that a supplied BPM cannot bypass detected automation or any unreadable
tempo, that valid constant overrides still log and preserve existing arithmetic,
and nonfinite input/output numbers produce AbletonError. These tests exercise
the repository's legacy synthetic fixture only. They do not establish complete
latest-version XML layout coverage, which remains blocked on T124-1.
