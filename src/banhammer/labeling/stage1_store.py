"""Reads and writes the artifacts of the Stage-1 labelling in one output directory."""

from pathlib import Path

import polars as pl

from banhammer.core.atomic_write import atomic_destination
from banhammer.labeling.constants import STAGE1_LABELS_FILE_NAME, STAGE1_METRICS_FILE_NAME
from banhammer.labeling.stage1_metrics import Stage1Metrics
from banhammer.labeling.stage1_schema import Stage1LabelsSchema
from banhammer.messages import validate_frame


class Stage1Store:
    """The output directory of the Stage-1 labelling: the labels and the metrics.

    A frame that breaks `Stage1LabelsSchema` is never written and a file that breaks it is never
    returned (D28). Schema errors name checks and counts, never rows (H12). Every file is
    written atomically; the metrics are written last, so their presence means the labels were
    written in full.
    """

    def __init__(self, directory: Path) -> None:
        """Remember the directory; it is created on the first write."""
        self._directory = directory

    def write_labels(self, labels: pl.DataFrame) -> Path:
        """Validate `labels` against the schema and write them as Parquet.

        Raises:
            MessageSchemaError: The frame breaks the schema (the error of `validate_frame`).
        """
        validated = validate_frame(Stage1LabelsSchema, labels)
        path = self._path(STAGE1_LABELS_FILE_NAME)
        with atomic_destination(path) as temporary:
            validated.write_parquet(temporary)
        return path

    def read_labels(self) -> pl.DataFrame:
        """Read the labels back, validated against the schema.

        Raises:
            MessageSchemaError: The file breaks the schema.
        """
        return validate_frame(
            Stage1LabelsSchema, pl.read_parquet(self._directory / STAGE1_LABELS_FILE_NAME)
        )

    def write_metrics(self, metrics: Stage1Metrics) -> Path:
        """Write the metrics as JSON."""
        path = self._path(STAGE1_METRICS_FILE_NAME)
        with atomic_destination(path) as temporary:
            temporary.write_text(metrics.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return path

    def read_metrics(self) -> Stage1Metrics:
        """Read the metrics back."""
        text = (self._directory / STAGE1_METRICS_FILE_NAME).read_text(encoding="utf-8")
        return Stage1Metrics.model_validate_json(text)

    def _path(self, name: str) -> Path:
        self._directory.mkdir(parents=True, exist_ok=True)
        return self._directory / name
