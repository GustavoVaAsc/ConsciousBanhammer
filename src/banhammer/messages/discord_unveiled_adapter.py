"""Adapter for the Discord Unveiled dataset (`fvdfs41/Discord-Unveiled`), read from JSON Lines."""

import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import polars as pl

from banhammer.messages.constants import (
    DISCORD_ID_PREFIX,
    DISCORD_PLATFORM,
    DISCORD_TIMESTAMP_FORMAT,
    ID_SEPARATOR,
    LINE_COLUMN,
    MAX_TEXT_CHARS,
    MENTION_REPLACEMENTS,
    RECORD_COLUMN,
    RECORD_END,
    ROWS_COLUMN,
    SERVER_FILE_SUFFIX,
    SERVER_ID_PATTERN,
    SERVER_PREFIX_COLUMN,
    TAIL_BYTES,
    TOTAL_COLUMN,
    Column,
    IdKind,
    SourceField,
)
from banhammer.messages.errors import SourceFormatError
from banhammer.messages.manifest import IngestReport
from banhammer.messages.opaque_ids import opaque_id
from banhammer.messages.polars_guard import hidden_polars_errors

SOURCE_FIELDS: Mapping[str, pl.DataType | type[pl.DataType]] = {
    SourceField.ID: pl.String,
    SourceField.CHANNEL_ID: pl.String,
    SourceField.TIMESTAMP: pl.String,
    SourceField.CONTENT: pl.String,
    SourceField.IS_BOT: pl.Boolean,
    SourceField.MESSAGE_REFERENCE: pl.Struct({SourceField.REFERENCED_MESSAGE_ID: pl.String}),
}
SOURCE_SCHEMA = pl.Schema(SOURCE_FIELDS)
SOURCE_RECORD = pl.Struct(SOURCE_SCHEMA)


class DiscordUnveiledAdapter:
    """Maps the server files of Discord Unveiled onto the raw-message schema.

    Each file holds one JSON object per line, named `<server id>.json`. A file can end in a line
    cut short (the source's last write was interrupted). Polars cannot skip it, so such a file
    is read line by line instead: a line that does not end in `}` is not a record, it is dropped
    and counted, and `report` fails if there are more of them than such files. Every other file
    is read as JSON Lines with the explicit schema, which fails on any malformed line.
    Only the fields in `SOURCE_SCHEMA` are read, so the author, the embeds, the attachments, the
    channel name and the quoted message (`referenced_message`, which repeats another message's
    text and author) never leave the adapter. The parent of a reply is
    `message_reference.message_id`.

    The source hashes message ids but leaves channel and server ids as raw Discord snowflakes.
    Both are replaced before anything is written: the channel id by `opaque_id`, and the server
    id, which is the file name, by an `opaque_id` prefix of every message id and parent id. A
    reply therefore still joins its parent, only inside its own server, and two servers can never
    produce the same message id.

    Text is pseudonymized: user mentions (hashed in this source) become `<@user>`, role mentions
    `<@&id>` become `<@role>`, channel mentions `<#id>` become `<#channel>` and links naming a user
    or a channel become `<discord-link>`. A plain `@word` is left alone because it is often not a
    handle. Rows whose text is longer than `MAX_TEXT_CHARS` are dropped; rows with no text (an
    embed-only message) are kept for the build stage to count and drop. Everything is lazy and
    streamed, so a file of any size is never held in memory; `report` makes the one pass that
    counts what was dropped or rewritten.
    """

    def __init__(self, files: Sequence[Path], source: str) -> None:
        """Remember the server files and the source name written to the `source` column."""
        self._files = list(files)
        self._source = source

    def scan(self) -> pl.LazyFrame:
        """The files' messages in the `RawMessageSchema` columns.

        An unparseable timestamp becomes null instead of failing the scan, so no source value
        reaches an error message; `report` counts them and fails. Lines cut short are skipped;
        `report` counts them.

        Raises:
            SourceFormatError: There are no files, a file is missing, is not named
                `<server id>.json`, or is not a JSON file.
        """
        return (
            self._sources()
            .filter(self._within_limit())
            .select(
                (pl.col(SERVER_PREFIX_COLUMN) + pl.col(SourceField.ID)).alias(Column.MESSAGE_ID),
                pl.lit(self._source).alias(Column.SOURCE),
                pl.lit(DISCORD_PLATFORM).alias(Column.PLATFORM),
                self._channel().alias(Column.CHANNEL_ID),
                self._parent().alias(Column.PARENT_MESSAGE_ID),
                self._timestamp().alias(Column.TIMESTAMP),
                self._pseudonymized().alias(Column.TEXT),
                pl.col(SourceField.IS_BOT).alias(Column.IS_BOT),
            )
        )

    def report(self) -> IngestReport:
        """Count the rows written, the rows dropped and the mentions replaced.

        Raises:
            SourceFormatError: A file cannot be read as JSON Lines (the message names the polars
                error class and the failing file's position), more lines are cut short than there
                are files, or some timestamps cannot be parsed (the message names the column and
                the number of failing values); never a value.
        """
        truncated = self._count_truncated()
        within = self._within_limit()
        unparsed = self._timestamp().null_count() - pl.col(SourceField.TIMESTAMP).null_count()
        mentions = (
            self._text().filter(within).str.count_matches(pattern.pattern).sum().alias(placeholder)
            for pattern, placeholder in MENTION_REPLACEMENTS
        )
        counts = self._collect(
            self._sources().select(
                pl.len().alias(TOTAL_COLUMN),
                within.sum().alias(ROWS_COLUMN),
                unparsed.alias(SourceField.TIMESTAMP),
                *mentions,
            )
        )
        row = counts.row(0, named=True)
        self._require_parsed(row[SourceField.TIMESTAMP])
        return IngestReport(
            rows=row[ROWS_COLUMN],
            dropped_oversize=row[TOTAL_COLUMN] - row[ROWS_COLUMN],
            dropped_truncated=truncated,
            mentions_replaced={
                placeholder: row[placeholder] for _, placeholder in MENTION_REPLACEMENTS
            },
        )

    def _count_truncated(self) -> int:
        cut_files = self._cut_files()
        if not cut_files:
            return 0
        lines = pl.scan_lines(cut_files, name=LINE_COLUMN)
        truncated = int(self._collect(lines.select(self._is_truncated().sum())).item())
        if truncated > len(cut_files):
            message = (
                f"{truncated} line(s) are cut short, more than the {len(cut_files)} file(s) "
                "that end in one"
            )
            raise SourceFormatError(message)
        return truncated

    def _collect(self, frame: pl.LazyFrame) -> pl.DataFrame:
        try:
            with hidden_polars_errors():
                return frame.collect(engine="streaming")
        except SourceFormatError as error:
            message = f"{error}, {self._locate_failing_file()}"
            raise SourceFormatError(message) from None

    def _locate_failing_file(self) -> str:
        for position, path in enumerate(self._files, start=1):
            try:
                self._server_file(path).select(pl.col(SourceField.ID).null_count()).collect(
                    engine="streaming"
                )
            except pl.exceptions.PolarsError:
                return f"in source file {position} of {len(self._files)}"
        return f"in none of the {len(self._files)} source file(s) read on its own"

    def _require_parsed(self, unparsed: int) -> None:
        if unparsed:
            message = (
                f"column {SourceField.TIMESTAMP.value!r}: {unparsed} value(s) cannot be parsed"
            )
            raise SourceFormatError(message)

    def _sources(self) -> pl.LazyFrame:
        return pl.concat([self._server_file(path) for path in self._existing_files()])

    def _existing_files(self) -> list[Path]:
        if not self._files:
            message = "no source files were given"
            raise SourceFormatError(message)
        missing = [path.name for path in self._files if not path.is_file()]
        if missing:
            message = f"{len(missing)} source file(s) not found"
            raise SourceFormatError(message)
        return self._files

    def _cut_files(self) -> list[Path]:
        return [path for path in self._existing_files() if _ends_in_cut_line(path)]

    def _server_file(self, path: Path) -> pl.LazyFrame:
        if path.suffix != SERVER_FILE_SUFFIX or not re.fullmatch(SERVER_ID_PATTERN, path.stem):
            message = (
                f"a source file is not a server file: expected <server id>{SERVER_FILE_SUFFIX}"
            )
            raise SourceFormatError(message)
        server = opaque_id(IdKind.SERVER, path.stem)
        prefix = f"{DISCORD_ID_PREFIX}{ID_SEPARATOR}{server}{ID_SEPARATOR}"
        records = self._skipping_cut_lines(path) if _ends_in_cut_line(path) else self._ndjson(path)
        return records.with_columns(pl.lit(prefix).alias(SERVER_PREFIX_COLUMN))

    def _ndjson(self, path: Path) -> pl.LazyFrame:
        return pl.scan_ndjson(path, schema=SOURCE_SCHEMA)

    def _skipping_cut_lines(self, path: Path) -> pl.LazyFrame:
        return (
            pl.scan_lines(path, name=LINE_COLUMN)
            .filter(self._is_record())
            .select(pl.col(LINE_COLUMN).str.json_decode(SOURCE_RECORD).alias(RECORD_COLUMN))
            .unnest(RECORD_COLUMN)
        )

    def _is_record(self) -> pl.Expr:
        return pl.col(LINE_COLUMN).str.ends_with(RECORD_END)

    def _is_truncated(self) -> pl.Expr:
        return ~self._is_record() & (pl.col(LINE_COLUMN) != "")

    def _text(self) -> pl.Expr:
        return pl.col(SourceField.CONTENT).fill_null("")

    def _within_limit(self) -> pl.Expr:
        return self._text().str.len_chars() <= MAX_TEXT_CHARS

    def _pseudonymized(self) -> pl.Expr:
        text = self._text()
        for pattern, placeholder in MENTION_REPLACEMENTS:
            text = text.str.replace_all(pattern.pattern, placeholder, literal=False)
        return text

    def _channel(self) -> pl.Expr:
        return pl.col(SourceField.CHANNEL_ID).map_batches(
            _opaque_channels, return_dtype=pl.String, is_elementwise=True
        )

    def _parent(self) -> pl.Expr:
        target = pl.col(SourceField.MESSAGE_REFERENCE).struct.field(
            SourceField.REFERENCED_MESSAGE_ID
        )
        return pl.when(target.is_not_null() & (target != "")).then(
            pl.col(SERVER_PREFIX_COLUMN) + target
        )

    def _timestamp(self) -> pl.Expr:
        return pl.col(SourceField.TIMESTAMP).str.to_datetime(
            DISCORD_TIMESTAMP_FORMAT, time_unit="us", time_zone="UTC", strict=False
        )


def _opaque_channels(batch: pl.Series) -> pl.Series:
    """Replace the raw channel ids of a batch, hashing each distinct id once per batch."""
    opaque = {
        channel: f"{DISCORD_ID_PREFIX}{ID_SEPARATOR}{opaque_id(IdKind.CHANNEL, channel)}"
        for channel in batch.drop_nulls().unique()
    }
    return batch.replace_strict(opaque, default=None, return_dtype=pl.String)


def _ends_in_cut_line(path: Path) -> bool:
    """Whether the last line of a file does not end in `}`, judged from its last `TAIL_BYTES`."""
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        handle.seek(max(0, handle.tell() - TAIL_BYTES))
        tail = handle.read().rstrip()
    return bool(tail) and not tail.rsplit(b"\n", 1)[-1].endswith(RECORD_END.encode())
