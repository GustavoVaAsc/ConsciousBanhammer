"""Reads and writes the artifacts of the command filter in one output directory."""

from pathlib import Path

import polars as pl

from banhammer.core.atomic_write import atomic_destination
from banhammer.labeling.command_manifest import CommandManifest
from banhammer.labeling.constants import (
    COMMAND_FLAGS_FILE_NAME,
    COMMAND_MANIFEST_FILE_NAME,
    COMMAND_SAMPLE_FILE_NAME,
)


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
