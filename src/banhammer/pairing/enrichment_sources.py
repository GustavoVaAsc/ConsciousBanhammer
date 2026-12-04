"""What the enrichment build reads: the frozen pool and the mining and external artifacts."""

from pathlib import Path

import polars as pl

from banhammer.messages import (
    ExternalStore,
    MessagesSchema,
    MessageStore,
    MiningColumn,
    MiningStore,
    validate_lazy_data,
)
from banhammer.pairing.constants import Column
from banhammer.pairing.enrichment_builder import FrozenPool
from banhammer.pairing.guarded_read import guarded_read
from banhammer.pairing.store import PairingStore

DRAW_COLUMNS = (Column.MESSAGE_ID, Column.DRAW_PROBABILITY)
ELIGIBLE_SCHEMA = {Column.STRATUM: pl.Int64, Column.LANGUAGE: pl.String, "eligible": pl.Int64}
MINED_EXTRA = (Column.MESSAGE_ID, Column.DRAW_PROBABILITY, Column.STRATUM)


class EnrichmentSources:
    """Reads the frozen artifacts, the mined messages and the drawn external messages."""

    def __init__(self, messages: Path, pairing: Path, mining: Path, external: Path) -> None:
        """Read the messages boundary from `messages`, the pairing artifacts from `pairing`.

        The mining artifacts are read from `mining` and the external ones from `external`.
        """
        self._messages = MessageStore(messages)
        self._pairing = PairingStore(pairing)
        self._mining = MiningStore(mining)
        self._external = ExternalStore(external)

    def frozen(self) -> FrozenPool:
        """The frozen pool, each artifact validated against its schema.

        Raises:
            ArtifactError: A file is missing or unreadable.
            MessageSchemaError: A file breaks its schema.
        """

        def read_messages() -> pl.DataFrame:
            lazy = self._messages.read_messages()
            validate_lazy_data(MessagesSchema, lazy)
            return lazy.collect()

        candidates = guarded_read("mining candidates", self._mining.read_candidates)
        mining = guarded_read("mining manifest", self._mining.read_manifest)
        return FrozenPool(
            messages=guarded_read("messages boundary", read_messages),
            message_partitions=self._pairing.read_message_partitions(),
            ruleset_partitions=self._pairing.read_ruleset_partitions(),
            pairs=self._pairing.read_pairs(),
            manifest=self._pairing.read_manifest(),
            eligible=pl.DataFrame(
                [cell.model_dump() for cell in mining.eligible], schema=ELIGIBLE_SCHEMA
            ),
            draws=candidates.filter(pl.col(MiningColumn.IN_POOL)).select(*DRAW_COLUMNS),
        )

    def mined(self) -> pl.DataFrame:
        """The mined messages with the draw probability and the stratum of their candidate row."""
        candidates = self._mining.read_candidates().select(*MINED_EXTRA)
        return guarded_read("mined messages", self._mining.read_mined).join(
            candidates, on=Column.MESSAGE_ID, how="left", maintain_order="left"
        )

    def external(self) -> pl.DataFrame:
        """The drawn external messages, with `training_only` and `draw_probability`."""
        return guarded_read("external messages", self._external.read_messages)

    def raw(self) -> pl.LazyFrame:
        """A lazy scan of the raw messages, for the parents that are in no pool."""
        return guarded_read("raw messages", self._messages.read_raw)
