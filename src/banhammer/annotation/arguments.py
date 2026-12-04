"""The command line of the labelling app."""

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field

from banhammer.annotation.constants import DEFAULT_PORT
from banhammer.core.constants import ANNOTATOR_PATTERN


class AppArguments(BaseModel):
    """Where the items are, where the labels go, who labels, and the local port to serve on.

    These are choices of one session, not tunables of a result, so they are not in `params.yaml`.
    `annotator` is a pseudonym (lower-case letters, digits, `_` and `-`, at most 32), because it
    is stored in every record of a file that git tracks.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    items: Path
    output: Path
    annotator: str = Field(pattern=ANNOTATOR_PATTERN)
    port: int = Field(ge=1, le=65535)

    @classmethod
    def parse(cls, argv: Sequence[str]) -> Self:
        """Read the arguments from `argv` (without the program name)."""
        parser = argparse.ArgumentParser(
            prog="python -m banhammer.annotation.label_app",
            description="Label message pairs by hand in a local web page (127.0.0.1 only).",
        )
        parser.add_argument("--items", type=Path, required=True, help="jsonl of PilotItem")
        parser.add_argument("--output", type=Path, required=True, help="append-only label jsonl")
        parser.add_argument("--annotator", required=True, help="pseudonym stored in every record")
        parser.add_argument("--port", type=int, default=DEFAULT_PORT)
        namespace = parser.parse_args(argv)
        return cls(
            items=namespace.items,
            output=namespace.output,
            annotator=namespace.annotator,
            port=namespace.port,
        )
