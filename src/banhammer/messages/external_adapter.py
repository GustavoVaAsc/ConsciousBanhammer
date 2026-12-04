"""Adapter of an external labelled set: its files read into the few fields the pool needs (D44)."""

import logging
from collections.abc import Sequence
from pathlib import Path

import polars as pl

from banhammer.messages.constants import (
    CLANDESTINO_RATING_FIELD,
    EXTERNAL_BATCH_ROWS,
    MAX_TEXT_CHARS,
    ExternalField,
    ExternalSet,
    IdKind,
)
from banhammer.messages.errors import ExternalSetError, IdsOnlyFileError
from banhammer.messages.external_readers import EXTERNAL_READERS
from banhammer.messages.external_settings import AnnotatorMajority, ExternalSetSettings
from banhammer.messages.mining_signals import MinorSexualGuard
from banhammer.messages.opaque_ids import opaque_id

logger = logging.getLogger(__name__)

ROW_NUMBER = "_row"
BLOCK_PREFIX = "block"


class ExternalSetAdapter:
    """Reads the local files of one set into the few fields the pool needs.

    The fields are `source_key`, `text`, `label`, `thread` and `ai_generated`. The set is read in
    two passes, so a large set is never in memory with its text: `candidates` reads every row,
    drops what the pool cannot use and returns the fields without the text, and `texts` reads the
    text of the rows that were drawn.

    Only those fields leave the adapter (the owner asked to keep what the pool needs): the author,
    the identity-attack columns and the like are never read into the result. `source_key` is the
    id the set gives a row, or its row number when the set has none. Rows with blank text, rows
    longer than `MAX_TEXT_CHARS`, rows the minors guard flags and, when the set says so, rows with
    no usable label are dropped and counted; the counts are attributes after `candidates`. A file
    that holds no text column, as a set of tweet ids does, is refused with `IdsOnlyFileError`:
    ids are never hydrated. A polars error is re-raised as `ExternalSetError` with no cell value.
    """

    def __init__(
        self, name: ExternalSet, settings: ExternalSetSettings, guard: MinorSexualGuard
    ) -> None:
        """Read the set `name` as `settings` describes its columns, screened by `guard`."""
        self._name = name
        self._settings = settings
        self._guard = guard
        self.rows = 0
        self.dropped_blank = 0
        self.dropped_oversize = 0
        self.minor_excluded = 0
        self.unlabelled = 0
        self.dropped_unlabelled = 0

    def candidates(self, files: Sequence[Path]) -> pl.DataFrame:
        """The usable rows of `files` without their text, with a `thread` for every row.

        Raises:
            IdsOnlyFileError: A file has no text column.
            ExternalSetError: A file has an unknown suffix, cannot be read or lacks a configured
                column; the message names the column, never a value.
        """
        lazy = self._lazy(files)
        try:
            self._require_unique_keys(lazy)
            batches = [
                self._screened(batch)
                for batch in lazy.collect_batches(
                    chunk_size=EXTERNAL_BATCH_ROWS, maintain_order=True
                )
            ]
        except pl.exceptions.PolarsError as error:
            message = f"{self._name.value}: the file cannot be read ({type(error).__name__})"
            raise ExternalSetError(message) from error
        table = pl.concat(batches) if batches else self._empty()
        logger.info(
            "%s: %d rows read, %d blank, %d oversize, %d minors, %d without a label",
            self._name.value,
            self.rows,
            self.dropped_blank,
            self.dropped_oversize,
            self.minor_excluded,
            self.unlabelled,
        )
        return self._with_threads(table)

    def texts(self, files: Sequence[Path], keys: pl.Series) -> pl.DataFrame:
        """The `source_key` and `text` of the rows whose key is in `keys`."""
        wanted = self._lazy(files).filter(pl.col(ExternalField.SOURCE_KEY).is_in(keys.implode()))
        try:
            return wanted.select(ExternalField.SOURCE_KEY, ExternalField.TEXT).collect()
        except pl.exceptions.PolarsError as error:
            message = f"{self._name.value}: the text cannot be read ({type(error).__name__})"
            raise ExternalSetError(message) from error

    def _lazy(self, files: Sequence[Path]) -> pl.LazyFrame:
        frames = [self._read_file(path) for path in files]
        columns = self._settings.columns
        try:
            names = frames[0].collect_schema().names()
            if columns.text not in names:
                message = f"{self._name.value}: the file has no text column, only ids: not hydrated"
                raise IdsOnlyFileError(message)
            self._require_columns(names)
            joined = pl.concat(frames, how="vertical_relaxed").with_row_index(ROW_NUMBER)
            return joined.select(
                self._key(columns.source_id).alias(ExternalField.SOURCE_KEY),
                pl.col(columns.text).cast(pl.String).fill_null("").alias(ExternalField.TEXT),
                self._label().alias(ExternalField.LABEL),
                self._optional(columns.thread, pl.String).alias(ExternalField.THREAD),
                self._ai_flag(columns.ai_generated).alias(ExternalField.AI_GENERATED),
            )
        except pl.exceptions.PolarsError as error:
            message = f"{self._name.value}: the file cannot be read ({type(error).__name__})"
            raise ExternalSetError(message) from error

    def _read_file(self, path: Path) -> pl.LazyFrame:
        reader = EXTERNAL_READERS.get(path.suffix.lower())
        if reader is None:
            message = (
                f"{path.name}: a {path.suffix!r} file is not one of {sorted(EXTERNAL_READERS)}"
            )
            raise ExternalSetError(message)
        return reader(path)

    def _require_columns(self, names: list[str]) -> None:
        columns = self._settings.columns
        majority = columns.annotator_majority
        wanted = [columns.source_id, columns.label, columns.thread, columns.ai_generated]
        wanted.append(None if majority is None else majority.annotators)
        missing = [name for name in wanted if name is not None and name not in names]
        if missing:
            message = f"{self._name.value}: the file lacks the configured column(s) {missing}"
            raise ExternalSetError(message)

    def _require_unique_keys(self, lazy: pl.LazyFrame) -> None:
        repeated = lazy.select(pl.col(ExternalField.SOURCE_KEY).is_duplicated().sum()).collect()
        count = int(repeated.item())
        if count:
            message = (
                f"{self._name.value}: {count} row(s) share a source key with another, before any "
                "row is dropped; the draw and its probabilities need one row for each key"
            )
            raise ExternalSetError(message)

    def _screened(self, batch: pl.DataFrame) -> pl.DataFrame:
        self.rows += batch.height
        text = pl.col(ExternalField.TEXT)
        blank = text.str.strip_chars() == ""
        oversize = text.str.len_chars() > MAX_TEXT_CHARS
        self.dropped_blank += batch.filter(blank).height
        self.dropped_oversize += batch.filter(~blank & oversize).height
        usable = batch.filter(~blank & ~oversize)
        flagged = pl.Series(self._guard.flags(usable[ExternalField.TEXT].to_list()))
        self.minor_excluded += int(flagged.sum())
        screened = usable.filter(~flagged)
        missing = screened[ExternalField.LABEL].is_null()
        self.unlabelled += int(missing.sum())
        if self._settings.drop_unlabelled:
            self.dropped_unlabelled += int(missing.sum())
            screened = screened.filter(~missing)
        return screened.drop(ExternalField.TEXT)

    @staticmethod
    def _empty() -> pl.DataFrame:
        return pl.DataFrame(
            schema={
                ExternalField.SOURCE_KEY: pl.String,
                ExternalField.LABEL: pl.Float64,
                ExternalField.THREAD: pl.String,
                ExternalField.AI_GENERATED: pl.Boolean,
            }
        )

    def _with_threads(self, table: pl.DataFrame) -> pl.DataFrame:
        rows = self._settings.pseudo_thread_rows
        if rows is None:
            keys = table[ExternalField.SOURCE_KEY]
            return table.with_columns(pl.col(ExternalField.THREAD).fill_null(keys))
        hashed = [self._hash(key) for key in table[ExternalField.SOURCE_KEY]]
        position = pl.Series(hashed).arg_sort().arg_sort()
        blocks = [f"{BLOCK_PREFIX}{index // rows}" for index in position]
        return table.with_columns(pl.Series(ExternalField.THREAD, blocks, dtype=pl.String))

    def _hash(self, key: str) -> str:
        return opaque_id(IdKind.EXTERNAL_MESSAGE, f"{self._name.value}:{key}")

    @staticmethod
    def _key(source_id: str | None) -> pl.Expr:
        row = pl.col(ROW_NUMBER).cast(pl.String)
        return row if source_id is None else pl.col(source_id).cast(pl.String).fill_null(row)

    @staticmethod
    def _optional(column: str | None, dtype: pl.DataType | type[pl.DataType]) -> pl.Expr:
        return (
            pl.lit(None, dtype=dtype)
            if column is None
            else pl.col(column).cast(dtype, strict=False)
        )

    def _label(self) -> pl.Expr:
        columns = self._settings.columns
        if columns.annotator_majority is not None:
            return _majority_label(columns.annotator_majority)
        return self._optional(columns.label, pl.Float64)

    def _ai_flag(self, column: str | None) -> pl.Expr:
        if column is None:
            return pl.lit(value=False)
        marked = pl.col(column).cast(pl.String).str.to_lowercase()
        return marked.is_in([value.lower() for value in self._settings.ai_values]).fill_null(
            value=False
        )


def _majority_label(rule: AnnotatorMajority) -> pl.Expr:
    ratings = pl.col(rule.annotators).list.eval(
        pl.element().struct.field(CLANDESTINO_RATING_FIELD).cast(pl.Int64, strict=False)
    )
    count = ratings.list.len()
    harmful = ratings.list.eval((pl.element() >= rule.harmful_from).cast(pl.Float64)).list.mean()
    benign = ratings.list.eval((pl.element() <= rule.benign_to).cast(pl.Float64)).list.mean()
    enough = count >= rule.min_annotators
    return (
        pl.when(enough & (harmful > rule.min_share))
        .then(pl.lit(1.0))
        .when(enough & (benign > rule.min_share))
        .then(pl.lit(0.0))
        .otherwise(None)
    )
