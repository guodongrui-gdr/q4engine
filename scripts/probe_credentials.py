"""Explicit, per-target Bearer token options for the HTTP probes."""

import argparse
import os
import stat
import sys
import urllib.parse
from pathlib import Path

MAX_TOKEN_BYTES = 4096


def _read_token(filename: str) -> str:
    path = Path(filename)
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise argparse.ArgumentTypeError("expected a readable token file")
            if st.st_mode & 0o077:
                print(
                    f"WARNING: token file '{filename}' is accessible by group/others "
                    f"(mode {stat.S_IMODE(st.st_mode):04o}); recommend chmod 0600.",
                    file=sys.stderr,
                )
            with os.fdopen(fd, "rb", closefd=False) as fh:
                raw = fh.read(MAX_TOKEN_BYTES + 1)
        finally:
            os.close(fd)
        if len(raw) > MAX_TOKEN_BYTES:
            raise argparse.ArgumentTypeError(
                f"token file exceeds maximum allowed size ({MAX_TOKEN_BYTES} bytes)"
            )
        token = raw.removesuffix(b"\n").removesuffix(b"\r")
    except argparse.ArgumentTypeError:
        raise
    except (OSError, ValueError):
        raise argparse.ArgumentTypeError("could not read token file") from None
    # Validate before constructing any HTTP connection, including raw-socket
    # requests. Never include token data in a parser or protocol error.
    if not token or any(c < 33 or c > 126 for c in token):
        raise argparse.ArgumentTypeError("expected one nonempty ASCII token without whitespace")
    return token.decode("ascii")


def add_api_key_options(parser: argparse.ArgumentParser, option: str, description: str) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument(option, default="", help=description)
    group.add_argument(
        option + "-file",
        dest=option.removeprefix("--").replace("-", "_"),
        type=_read_token,
        default=argparse.SUPPRESS,
        metavar="PATH",
        help=f"Read the token for {option} from a single-line file",
    )


def redact(text: str, key: str) -> str:
    """Remove credentials echoed in diagnostic text before truncating it."""
    if not key:
        return text
    redacted = text.replace(key, "[REDACTED]")
    quoted = urllib.parse.quote(key, safe="")
    if quoted != key:
        redacted = redacted.replace(quoted, "[REDACTED]")
    return redacted
