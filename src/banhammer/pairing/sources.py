"""The S1 and S2 artifacts pairing reads, validated against their boundary schemas."""

from pathlib import Path

import polars as pl

from banhammer.messages import (
    MessagesSchema,
    MessageStore,
    validate_frame,
    validate_lazy_data,
)
from banhammer.pairing.constants import Column
from banhammer.pairing.guarded_read import guarded_read
from banhammer.pairing.pair_builder import PairingInputs
from banhammer.rules import (
    CANONICAL_CLUSTERS_FILE_NAME,
    RULESETS_FILE_NAME,
    CanonicalClustersSchema,
    RulesetsSchema,
)

SOURCE_COLUMNS = (
    Column.MESSAGE_ID,
    Column.CHANNEL_ID,
    Column.DUP_GROUP_ID,
    Column.LANGUAGE,
)
POOL_COLUMNS = (
    Column.MESSAGE_ID,
    Column.CHANNEL_ID,
    Column.PARENT_MESSAGE_ID,
    Column.TEXT,
    Column.LANGUAGE,
    Column.DUP_GROUP_ID,
)


class PairingSources:
    """Reads the rulesets, the canonical clusters, the message pool and the raw messages."""

    def __init__(self, messages_dir: Path, rules_dir: Path) -> None:
        """Read the messages artifacts from `messages_dir` and the rules ones from `rules_dir`."""
        self._messages = MessageStore(messages_dir)
        self._rules_dir = rules_dir

    def read(self) -> PairingInputs:
        """Read and validate everything the build needs; the raw messages stay a lazy scan.

        Raises:
            ArtifactError: A file is missing or unreadable.
            MessageSchemaError: A file breaks its boundary schema.
        """
        return PairingInputs(
            rulesets=self.rulesets(),
            clusters=self.clusters(),
            messages=self.pool(),
            raw=guarded_read("raw messages", self._messages.read_raw),
        )

    def rulesets(self) -> pl.DataFrame:
        """The rulesets manifest of S1."""
        return validate_frame(RulesetsSchema, self._read_rules(RULESETS_FILE_NAME))

    def clusters(self) -> pl.DataFrame:
        """The canonical clusters boundary of S1."""
        return validate_frame(
            CanonicalClustersSchema, self._read_rules(CANONICAL_CLUSTERS_FILE_NAME)
        )

    def pool(self) -> pl.DataFrame:
        """The columns pairing needs of the messages boundary, validated in full."""

        def read() -> pl.DataFrame:
            lazy = self._messages.read_messages()
            validate_lazy_data(MessagesSchema, lazy)
            return lazy.select(*POOL_COLUMNS).collect()

        return guarded_read("messages boundary", read)

    def message_columns(self) -> pl.DataFrame:
        """The id, channel, duplicate group and language of every message, without the text."""

        def read() -> pl.DataFrame:
            return self._messages.read_messages().select(*SOURCE_COLUMNS).collect()

        return guarded_read("messages boundary", read)

    def _read_rules(self, name: str) -> pl.DataFrame:
        path = self._rules_dir / name
        return guarded_read(str(path), lambda: pl.read_parquet(path))
