"""Reads and writes the artifacts of the command filter in one output directory."""

from pathlib import Path

import polars as pl

from banhammer.core.atomic_write import atomic_destination
from banhammer.labeling.command_manifest import CommandManifest
from banhammer.labeling.constants import (
    COMMAND_CLASS_COLUMN,
    COMMAND_FLAGS_FILE_NAME,
    COMMAND_MANIFEST_FILE_NAME,
    COMMAND_SAMPLE_FILE_NAME,
    FLAGS_SCHEMA,
    MESSAGE_ID_COLUMN,
    CommandClass,
)
from banhammer.labeling.errors import CommandFlagsError


class CommandStore:
    """The output directory of the command filter: flags, manifest and hand-check sample.

    Every file is written atomically. The sample holds message text, so it stays under the
    DVC-tracked data directory, never in git.
    """

    def __init__(self, directory: Path) -> None:
        """Remember the directory; it is created on the first write."""
        self._directory = directory

    def write_flags(self, flags: pl.DataFrame) -> Path:
        """Write the flags as Parquet."""
        path = self._path(COMMAND_FLAGS_FILE_NAME)
        with atomic_destination(path) as temporary:
            flags.write_parquet(temporary)
        return path

    def read_flags(self) -> pl.DataFrame:
        """Read the flags back."""
        return pl.read_parquet(self._directory / COMMAND_FLAGS_FILE_NAME)

    def read_classes(self) -> dict[str, CommandClass | None]:
        """Read the flags as a mapping from message id to class; null means unknown.

        Raises:
            CommandFlagsError: The file does not hold the flags schema, has a null message id,
                lists a message twice or holds a class that is not one of `CommandClass`. The
                message never carries text.
        """
        flags = self.read_flags()
        if flags.schema != FLAGS_SCHEMA:
            message = f"{COMMAND_FLAGS_FILE_NAME}: columns {dict(flags.schema)} are not the flags"
            raise CommandFlagsError(message)
        ids = flags[MESSAGE_ID_COLUMN]
        if ids.null_count():
            message = f"{COMMAND_FLAGS_FILE_NAME}: {ids.null_count()} null message id(s)"
            raise CommandFlagsError(message)
        if ids.n_unique() != ids.len():
            message = (
                f"{COMMAND_FLAGS_FILE_NAME}: {ids.len() - ids.n_unique()} repeated message id(s)"
            )
            raise CommandFlagsError(message)
        try:
            return {
                message_id: None if value is None else CommandClass(value)
                for message_id, value in zip(ids, flags[COMMAND_CLASS_COLUMN], strict=True)
            }
        except ValueError as error:
            message = f"{COMMAND_FLAGS_FILE_NAME}: a command class is not a known one"
            raise CommandFlagsError(message) from error

    def write_manifest(self, manifest: CommandManifest) -> Path:
        """Write the manifest as JSON."""
        path = self._path(COMMAND_MANIFEST_FILE_NAME)
        with atomic_destination(path) as temporary:
            temporary.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return path

    def read_manifest(self) -> CommandManifest:
        """Read the manifest back."""
        text = (self._directory / COMMAND_MANIFEST_FILE_NAME).read_text(encoding="utf-8")
        return CommandManifest.model_validate_json(text)

    def write_sample(self, sample: pl.DataFrame) -> Path:
        """Write the hand-check sample as JSON lines, not CSV, so no cell is a formula."""
        path = self._path(COMMAND_SAMPLE_FILE_NAME)
        with atomic_destination(path) as temporary:
            sample.write_ndjson(temporary)
        return path

    def _path(self, name: str) -> Path:
        self._directory.mkdir(parents=True, exist_ok=True)
        return self._directory / name
