"""Parquet and JSON files of the enriched pool, validated on every write and every read (D44).

The enriched pool is a directory with the file names of the frozen artifacts (the messages
boundary, the two partition tables, the pairs and their manifest), so the split invariants and the
stages that read pairing artifacts read it unchanged, and three files of its own: the stratum of
each message, the sampling design of each pair and the enrichment manifest.
"""

import logging
from pathlib import Path

import polars as pl
from pydantic import ValidationError

from banhammer.core.atomic_write import atomic_destination
from banhammer.messages import MessageStore, validate_frame
from banhammer.pairing.constants import (
    ENRICHMENT_MANIFEST_FILE_NAME,
    MESSAGE_SOURCES_FILE_NAME,
    PAIR_SAMPLING_FILE_NAME,
)
from banhammer.pairing.enrichment_builder import EnrichmentBuild
from banhammer.pairing.enrichment_records import (
    EnrichmentManifest,
    MessageSourcesSchema,
    PairSamplingSchema,
)
from banhammer.pairing.errors import ArtifactError
from banhammer.pairing.guarded_read import guarded_read
from banhammer.pairing.pair_builder import PairBuild
from banhammer.pairing.store import PairingStore

logger = logging.getLogger(__name__)


class EnrichmentStore:
    """Reads and writes the artifacts of the enriched pool in one directory."""

    def __init__(self, directory: Path) -> None:
        """Use `directory` for every artifact; it is created on the first write."""
        self._directory = directory
        self._messages = MessageStore(directory)
        self._pairing = PairingStore(directory)

    def write(self, build: EnrichmentBuild) -> None:
        """Write the enriched messages, the sources, the sampling, the manifest and the pairs.

        Every frame is validated before any file is written, and the pairs are written last, so a
        reader that finds them also finds the other files of the same run.

        Raises:
            MessageSchemaError: A frame breaks its schema (the error of `validate_frame`).
        """
        sources = validate_frame(MessageSourcesSchema, build.message_sources)
        sampling = validate_frame(PairSamplingSchema, build.pair_sampling)
        self._messages.write_messages(build.messages)
        self._write_parquet(sources, MESSAGE_SOURCES_FILE_NAME)
        self._write_parquet(sampling, PAIR_SAMPLING_FILE_NAME)
        self._write_manifest(build.manifest)
        self._pairing.write(
            PairBuild(
                build.pairs,
                build.ruleset_partitions,
                build.message_partitions,
                build.pairing_manifest,
            )
        )

    def read_message_sources(self) -> pl.DataFrame:
        """Read the stratum of every message of the enriched pool, validated.

        Raises:
            ArtifactError: The file is missing or unreadable.
            MessageSchemaError: The file breaks `MessageSourcesSchema`.
        """
        path = self._directory / MESSAGE_SOURCES_FILE_NAME
        frame = guarded_read(str(path), lambda: pl.read_parquet(path))
        return validate_frame(MessageSourcesSchema, frame)

    def read_pair_sampling(self) -> pl.DataFrame:
        """Read the sampling design of every pair, validated, with the errors of the sources."""
        path = self._directory / PAIR_SAMPLING_FILE_NAME
        frame = guarded_read(str(path), lambda: pl.read_parquet(path))
        return validate_frame(PairSamplingSchema, frame)

    def read_manifest(self) -> EnrichmentManifest:
        """Read the enrichment manifest back.

        Raises:
            ArtifactError: The file is missing or unreadable, or is not a manifest of this
                version. The message never quotes the file.
        """
        path = self._directory / ENRICHMENT_MANIFEST_FILE_NAME
        text = guarded_read(str(path), lambda: path.read_text(encoding="utf-8"))
        try:
            return EnrichmentManifest.model_validate_json(text)
        except ValidationError as error:
            message = f"{path}: not a manifest of this enrichment version: rerun enrichment_build"
            raise ArtifactError(message) from error

    def _write_manifest(self, manifest: EnrichmentManifest) -> None:
        self._directory.mkdir(parents=True, exist_ok=True)
        with atomic_destination(self._directory / ENRICHMENT_MANIFEST_FILE_NAME) as temporary:
            temporary.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")

    def _write_parquet(self, frame: pl.DataFrame, name: str) -> None:
        self._directory.mkdir(parents=True, exist_ok=True)
        with atomic_destination(self._directory / name) as temporary:
            frame.write_parquet(temporary)
        logger.info("wrote %s: %d rows", name, frame.height)
