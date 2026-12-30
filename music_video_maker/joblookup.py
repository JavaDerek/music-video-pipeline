"""Look up a render job by the token it was submitted with.

``python -m music_video_maker.joblookup TOKEN [--comfyui URL]`` asks ComfyUI
what became of the job ``ComfyUIExecutionClient.execute(..., job_token=TOKEN)``
submitted, for the case where the reply to the submission was lost. It sends
only ``GET``\\ s (see ``ComfyUIExecutionClient.find_job``).
"""

from __future__ import annotations

import argparse
import json
import sys

import requests

from music_video_maker.config import DEFAULT_COMFYUI_URL
from music_video_maker.execution import (
    ComfyUIExecutionClient,
    JobLookupError,
    valid_job_token,
)

_EXIT_FOUND = 0
_EXIT_NOT_FOUND = 1
_EXIT_FAILED = 2

_DESCRIPTION = """\
Look up a ComfyUI job by the token it was submitted with. Sends only GETs.

Prints one line of JSON: {"token", "state", "prompt_ids"}, where state is
queued, running, finished, failed or not found. More than one id in prompt_ids
means the job was submitted more than once.

Exit status: 0 the job was found, in any state; 1 not found; 2 the lookup
itself failed, or the token is malformed.

"not found" means only that this server, asked just now, showed no such job. It
does not mean the job is gone or was never accepted: a submission may still be
on its way to a queue that looks empty, the server may have been restarted, and
an older server keeps the token only in the job's extra data, of which only the
newest history entries are searched. A failed lookup (exit 2) says nothing at
all about the job.
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m music_video_maker.joblookup",
        description=_DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("token", help="the job's token: a UUID, lowercase and hyphenated")
    parser.add_argument(
        "--comfyui", default=DEFAULT_COMFYUI_URL, help="ComfyUI's address (default: %(default)s)"
    )
    return parser


def main(argv: list[str] | None = None, *, session: requests.Session | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not valid_job_token(args.token):
        sys.stderr.write(
            f"not a job token (a UUID in canonical lowercase hyphenated form): {args.token!r}\n"
        )
        return _EXIT_FAILED

    client = ComfyUIExecutionClient(args.comfyui, session=session)
    try:
        sighting = client.find_job(args.token)
    except JobLookupError as exc:
        sys.stderr.write(f"lookup failed: {exc}\n")
        return _EXIT_FAILED

    answer = {
        "token": sighting.token,
        "state": sighting.state,
        "prompt_ids": list(sighting.prompt_ids),
    }
    sys.stdout.write(json.dumps(answer) + "\n")
    return _EXIT_NOT_FOUND if sighting.state == "not found" else _EXIT_FOUND


if __name__ == "__main__":  # pragma: no cover - exercised via main()
    sys.exit(main())
