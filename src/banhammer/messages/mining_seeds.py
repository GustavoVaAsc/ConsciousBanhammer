"""The owner-confirmed positives that seed the neighbour signal: their message ids only (D44)."""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from banhammer.embeddings import Embedder
from banhammer.messages.constants import SEED_ID_FIELD, SEED_ID_PATTERN, Column
from banhammer.messages.errors import MiningError


class SeedIdReader:
    """Reads the ids of the confirmed positives from a JSON Lines file, one object a line."""

    def __init__(self, path: Path) -> None:
        """Read the tracked file at `path`; an empty file means there are no seeds."""
        self._path = path

    def read(self) -> tuple[str, ...]:
        """The message ids, in file order and without repeats.

        Raises:
            MiningError: The file is missing, or a line is not an object with a string
                `message_id`; the message names the line number, never its content.
        """
        if not self._path.is_file():
            message = f"{self._path}: the file of confirmed positives is missing"
            raise MiningError(message)
        lines = self._path.read_text(encoding="utf-8").splitlines()
        ids = [self._id(number, line) for number, line in enumerate(lines, start=1) if line.strip()]
        return tuple(dict.fromkeys(ids))

    def _id(self, number: int, line: str) -> str:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            record = None
        value = record.get(SEED_ID_FIELD) if isinstance(record, dict) else None
        well_formed = (
            isinstance(record, dict)
            and set(record) == {SEED_ID_FIELD}
            and isinstance(value, str)
            and SEED_ID_PATTERN.fullmatch(value) is not None
        )
        if not well_formed or not isinstance(value, str):
            message = (
                f"{self._path}: line {number} is not exactly an object with a message id as "
                f"'{SEED_ID_FIELD}'"
            )
            raise MiningError(message)
        return value


class SeedEmbedder:
    """Embeds the texts of the confirmed positives, found in the frozen pool by their ids."""

    def __init__(self, embedder: Embedder) -> None:
        """Embed with `embedder`, the project's LaBSE."""
        self._embedder = embedder

    def embed(self, seed_ids: Sequence[str], messages: pl.DataFrame) -> NDArray[np.float32]:
        """The unit-norm embedding of each seed message, in the order of `seed_ids`.

        `messages` has `message_id` and `text`.

        Raises:
            MiningError: A seed id is not in `messages`; the message gives the count only.
        """
        texts = dict(zip(messages[Column.MESSAGE_ID], messages[Column.TEXT], strict=True))
        missing = [seed for seed in seed_ids if seed not in texts]
        if missing:
            message = f"{len(missing)} confirmed positive(s) are not messages of the pool"
            raise MiningError(message)
        return self._embedder.encode([texts[seed] for seed in seed_ids])
