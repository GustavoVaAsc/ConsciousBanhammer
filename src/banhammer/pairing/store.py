"""Parquet and JSON files of the pairing artifacts, validated on every write and every read."""

import logging
from pathlib import Path

import pandera.polars as pa
import polars as pl
from pydantic import ValidationError

from banhammer.core.atomic_write import atomic_destination
from banhammer.messages import validate_frame
from banhammer.pairing.constants import (
    MESSAGE_PARTITIONS_FILE_NAME,
    PAIRS_FILE_NAME,
    PAIRS_MANIFEST_FILE_NAME,
    RULESET_PARTITIONS_FILE_NAME,
)
from banhammer.pairing.errors import ArtifactError
from banhammer.pairing.guarded_read import guarded_read
from banhammer.pairing.manifest import PairsManifest
from banhammer.pairing.pair_builder import PairBuild
from banhammer.pairing.schemas import MessagePartitionsSchema, PairsSchema, RulesetPartitionsSchema

logger = logging.getLogger(__name__)


class PairingStore:
    """Reads and writes the S3 artifacts in one directory under their fixed file names.

    A frame that breaks its schema is never written and a file that breaks it is never returned
    (D28). Schema errors name checks and counts, never rows, because the pairs hold the text of
    parent messages (H12).
    """

    def __init__(self, directory: Path) -> None:
        """Use `directory` for every artifact; it is created on the first write."""
        self._directory = directory

    def write(self, build: PairBuild) -> None:
        """Write the pairs, the two partition tables and the manifest.

        Every frame is validated before any file is written. The pairs are replaced last, so a
        reader that finds them also finds the tables of the same run.

        Raises:
            MessageSchemaError: A frame breaks its schema (the error of `validate_frame`).
        """
        pairs = validate_frame(PairsSchema, build.pairs)
        rulesets = validate_frame(RulesetPartitionsSchema, build.ruleset_partitions)
        messages = validate_frame(MessagePartitionsSchema, build.message_partitions)
        self._write_parquet(messages, MESSAGE_PARTITIONS_FILE_NAME)
        self._write_parquet(rulesets, RULESET_PARTITIONS_FILE_NAME)
        self._write_manifest(build.manifest)
        self._write_parquet(pairs, PAIRS_FILE_NAME)

    def read_pairs(self) -> pl.DataFrame:
        """Read the pairs boundary.

        Raises:
            ArtifactError: The file is missing or unreadable.
            MessageSchemaError: The file breaks `PairsSchema`.
        """
        return self._read(PairsSchema, PAIRS_FILE_NAME)

    def read_ruleset_partitions(self) -> pl.DataFrame:
        """Read the table of ruleset partitions, with the errors of `read_pairs`."""
        return self._read(RulesetPartitionsSchema, RULESET_PARTITIONS_FILE_NAME)

    def read_message_partitions(self) -> pl.DataFrame:
        """Read the table of message partitions, with the errors of `read_pairs`."""
        return self._read(MessagePartitionsSchema, MESSAGE_PARTITIONS_FILE_NAME)

    def read_manifest(self) -> PairsManifest:
        """Read the manifest back.

        Raises:
            ArtifactError: The file is missing or unreadable, or does not match the manifest
                model, as the manifest of an older build does. The message never quotes the file.
        """
        path = self._directory / PAIRS_MANIFEST_FILE_NAME
        text = guarded_read(str(path), lambda: path.read_text(encoding="utf-8"))
        try:
            return PairsManifest.model_validate_json(text)
        except ValidationError as error:
            message = f"{path}: not a manifest of this version of pairing: rerun pairs_build"
            raise ArtifactError(message) from error

    def _write_manifest(self, manifest: PairsManifest) -> None:
        self._directory.mkdir(parents=True, exist_ok=True)
        with atomic_destination(self._directory / PAIRS_MANIFEST_FILE_NAME) as temporary:
            temporary.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")

    def _write_parquet(self, frame: pl.DataFrame, name: str) -> None:
        self._directory.mkdir(parents=True, exist_ok=True)
        with atomic_destination(self._directory / name) as temporary:
            frame.write_parquet(temporary)
        logger.info("wrote %s: %d rows", name, frame.height)

    def _read(self, schema: type[pa.DataFrameModel], name: str) -> pl.DataFrame:
        path = self._directory / name
        return validate_frame(schema, guarded_read(str(path), lambda: pl.read_parquet(path)))
