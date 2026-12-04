"""Reads and writes the artifacts of the mining stage in its output directory."""

from pathlib import Path

import polars as pl

from banhammer.core.atomic_write import atomic_destination
from banhammer.messages.constants import (
    MINED_MESSAGES_FILE_NAME,
    MINING_CANDIDATES_FILE_NAME,
    MINING_MANIFEST_FILE_NAME,
)
from banhammer.messages.mining_records import MiningCandidatesSchema, MiningManifest
from banhammer.messages.schemas import RawMessageSchema, validate_frame


class MiningStore:
    """The mining directory: candidates and mined messages as Parquet, the manifest as JSON.

    Frames are validated before anything is written. The mined messages hold message text, so
    they stay under the DVC-tracked data directory, never in git; the candidates hold ids and
    scores only.
    """

    def __init__(self, directory: Path) -> None:
        """Remember the directory; it is created on the first write."""
        self._directory = directory

    @property
    def directory(self) -> Path:
        """The directory the artifacts are written to."""
        return self._directory

    def write_candidates(self, candidates: pl.DataFrame) -> Path:
        """Validate `candidates` against `MiningCandidatesSchema` and write them."""
        return self._write_parquet(
            validate_frame(MiningCandidatesSchema, candidates), MINING_CANDIDATES_FILE_NAME
        )

    def read_candidates(self) -> pl.DataFrame:
        """Read the candidates back, validated."""
        frame = pl.read_parquet(self._directory / MINING_CANDIDATES_FILE_NAME)
        return validate_frame(MiningCandidatesSchema, frame)

    def write_mined(self, mined: pl.DataFrame) -> Path:
        """Validate the mined messages against `RawMessageSchema` and write them."""
        return self._write_parquet(
            validate_frame(RawMessageSchema, mined), MINED_MESSAGES_FILE_NAME
        )

    def read_mined(self) -> pl.DataFrame:
        """Read the mined messages back, in the raw-message schema."""
        frame = pl.read_parquet(self._directory / MINED_MESSAGES_FILE_NAME)
        return validate_frame(RawMessageSchema, frame)

    def write_manifest(self, manifest: MiningManifest) -> Path:
        """Write the manifest as JSON, last, so its presence means the other files are whole."""
        path = self._path(MINING_MANIFEST_FILE_NAME)
        with atomic_destination(path) as temporary:
            temporary.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return path

    def read_manifest(self) -> MiningManifest:
        """Read the manifest back."""
        text = (self._directory / MINING_MANIFEST_FILE_NAME).read_text(encoding="utf-8")
        return MiningManifest.model_validate_json(text)

    def _write_parquet(self, frame: pl.DataFrame, name: str) -> Path:
        path = self._path(name)
        with atomic_destination(path) as temporary:
            frame.write_parquet(temporary)
        return path

    def _path(self, name: str) -> Path:
        self._directory.mkdir(parents=True, exist_ok=True)
        return self._directory / name
