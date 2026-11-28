"""Adapter for the Discord Unveiled dataset (`fvdfs41/Discord-Unveiled`), read from JSON Lines."""

import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import polars as pl

from banhammer.messages.constants import (
    DISCORD_ID_PREFIX,
    DISCORD_PLATFORM,
    DISCORD_TIMESTAMP_FORMAT,
    ID_SEPARATOR,
    MAX_TEXT_CHARS,
    MENTION_REPLACEMENTS,
    ROWS_COLUMN,
    SERVER_FILE_SUFFIX,
    SERVER_ID_PATTERN,
    SERVER_PREFIX_COLUMN,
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


class DiscordUnveiledAdapter:
    """Maps the server files of Discord Unveiled onto the raw-message schema.

    Each file holds one JSON object per line, named `<server id>.json`. Only the fields in
    `SOURCE_SCHEMA` are read, so the author, the embeds, the attachments, the channel name and the
    quoted message (`referenced_message`, which repeats another message's text and author) never
    leave the adapter. The parent of a reply is `message_reference.message_id`.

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
        reaches an error message; `report` counts them and fails.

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
        """Count the rows written, the oversize rows dropped and the mentions replaced.

        Raises:
            SourceFormatError: A file cannot be read as JSON Lines, or some timestamps cannot be
                parsed; the message names the column and the number of failing values, never a
                value.
        """
        within = self._within_limit()
        unparsed = self._timestamp().null_count() - pl.col(SourceField.TIMESTAMP).null_count()
        with hidden_polars_errors():
            counts = (
                self._sources()
                .select(
                    pl.len().alias(TOTAL_COLUMN),
                    within.sum().alias(ROWS_COLUMN),
                    unparsed.alias(SourceField.TIMESTAMP),
                    *(
                        self._text()
                        .filter(within)
                        .str.count_matches(pattern.pattern)
                        .sum()
                        .alias(placeholder)
                        for pattern, placeholder in MENTION_REPLACEMENTS
                    ),
                )
                .collect(engine="streaming")
            )
        row = counts.row(0, named=True)
        self._require_parsed(row[SourceField.TIMESTAMP])
        return IngestReport(
            rows=row[ROWS_COLUMN],
            dropped_oversize=row[TOTAL_COLUMN] - row[ROWS_COLUMN],
            mentions_replaced={
                placeholder: row[placeholder] for _, placeholder in MENTION_REPLACEMENTS
            },
        )

    def _require_parsed(self, unparsed: int) -> None:
        if unparsed:
            message = (
                f"column {SourceField.TIMESTAMP.value!r}: {unparsed} value(s) cannot be parsed"
            )
            raise SourceFormatError(message)

    def _sources(self) -> pl.LazyFrame:
        if not self._files:
            message = "no source files were given"
            raise SourceFormatError(message)
        missing = [path.name for path in self._files if not path.is_file()]
        if missing:
            message = f"{len(missing)} source file(s) not found"
            raise SourceFormatError(message)
        return pl.concat([self._server_file(path) for path in self._files])

    def _server_file(self, path: Path) -> pl.LazyFrame:
        if path.suffix != SERVER_FILE_SUFFIX or not re.fullmatch(SERVER_ID_PATTERN, path.stem):
            message = (
                f"a source file is not a server file: expected <server id>{SERVER_FILE_SUFFIX}"
            )
            raise SourceFormatError(message)
        server = opaque_id(IdKind.SERVER, path.stem)
        prefix = f"{DISCORD_ID_PREFIX}{ID_SEPARATOR}{server}{ID_SEPARATOR}"
        return pl.scan_ndjson(path, schema=SOURCE_SCHEMA).with_columns(
            pl.lit(prefix).alias(SERVER_PREFIX_COLUMN)
        )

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
