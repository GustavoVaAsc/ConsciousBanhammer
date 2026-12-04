"""The hash of the frozen rows of the enriched artifacts: the frozen pool must stay a prefix (D44).

The enrichment adds rows after the frozen ones and recomputes nothing, so the first rows of each
enriched table are the frozen table, row for row. The build records a hash of each frozen table in
the manifest; the invariant suite hashes the same number of leading rows of the enriched table and
compares.
"""

import hashlib
from collections.abc import Mapping
from typing import Self

import polars as pl
from pydantic import BaseModel, ConfigDict


class TableHash(BaseModel):
    """The number of rows of a table and the sha256 of their CSV text."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rows: int
    sha256: str

    @classmethod
    def of(cls, table: pl.DataFrame) -> Self:
        """Hash `table` whole."""
        return cls(rows=table.height, sha256=_digest(table))

    def differs_from(self, enriched: pl.DataFrame) -> bool:
        """Whether the first `rows` rows of `enriched` are not the hashed table."""
        return enriched.height < self.rows or _digest(enriched.head(self.rows)) != self.sha256


class FrozenPrefix(BaseModel):
    """The hashes of the four frozen tables the enrichment keeps as the start of its own."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    messages: TableHash
    message_partitions: TableHash
    ruleset_partitions: TableHash
    pairs: TableHash

    @classmethod
    def of(cls, tables: Mapping[str, pl.DataFrame]) -> Self:
        """Hash the frozen tables, named as the fields of this record."""
        return cls.model_validate({name: TableHash.of(table) for name, table in tables.items()})

    def violations(self, enriched: Mapping[str, pl.DataFrame]) -> tuple[str, ...]:
        """The names of the enriched tables whose leading rows are not the frozen table."""
        hashes = {name: getattr(self, name) for name in type(self).model_fields}
        return tuple(
            f"{name}: the first {table_hash.rows} rows are not the frozen rows"
            for name, table_hash in hashes.items()
            if table_hash.differs_from(enriched[name])
        )


def _digest(table: pl.DataFrame) -> str:
    return hashlib.sha256(table.write_csv().encode()).hexdigest()
