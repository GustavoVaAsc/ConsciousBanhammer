"""Reads and writes the artifacts of the hosted Step-B labelling in one output directory."""

from collections.abc import Sequence
from pathlib import Path

import polars as pl

from banhammer.core.atomic_write import atomic_destination
from banhammer.labeling.constants import (
    PRIVATE_DIRECTORY_MODE,
    STEPB_LABELLING_METRICS_FILE_NAME,
    STEPB_LABELS_FILE_NAME,
    STEPB_SPOT_CHECK_FILE_NAME,
)
from banhammer.labeling.stepb_labelling_records import SpotCheckItem, StepBLabellingReport
from banhammer.labeling.stepb_labels_schema import StepBLabelsSchema
from banhammer.messages import validate_frame


class StepBLabellingStore:
    """The output directory of the hosted labelling: the labels, the spot-check queue, the metrics.

    A frame that breaks `StepBLabelsSchema` is never written and a file that breaks it is never
    returned (D28). Schema errors name checks and counts, never rows (H12). Every file is written
    atomically in a directory created owner-only (0700), because the labels are research data of
    a private pool; the metrics are written last, so their presence means the labels and the queue
    were written in full. All three hold ids, labels and numbers only.
    """

    def __init__(self, directory: Path) -> None:
        """Remember the directory; it is created on the first write."""
        self._directory = directory

    @property
    def metrics_path(self) -> Path:
        """Where the metrics file is or will be."""
        return self._directory / STEPB_LABELLING_METRICS_FILE_NAME

    def write_labels(self, labels: pl.DataFrame) -> Path:
        """Validate `labels` against the schema and write them as Parquet.

        Raises:
            MessageSchemaError: The frame breaks the schema (the error of `validate_frame`).
        """
        validated = validate_frame(StepBLabelsSchema, labels)
        path = self._path(STEPB_LABELS_FILE_NAME)
        with atomic_destination(path) as temporary:
            validated.write_parquet(temporary)
        return path

    def read_labels(self) -> pl.DataFrame:
        """Read the labels back, validated against the schema.

        Raises:
            MessageSchemaError: The file breaks the schema.
        """
        return validate_frame(
            StepBLabelsSchema, pl.read_parquet(self._directory / STEPB_LABELS_FILE_NAME)
        )

    def write_spot_check(self, items: Sequence[SpotCheckItem]) -> Path:
        """Write the spot-check queue as JSON Lines, one pair per line in rank order."""
        path = self._path(STEPB_SPOT_CHECK_FILE_NAME)
        with atomic_destination(path) as temporary:
            temporary.write_text(
                "".join(item.model_dump_json() + "\n" for item in items), encoding="utf-8"
            )
        return path

    def read_spot_check(self) -> tuple[SpotCheckItem, ...]:
        """Read the spot-check queue back."""
        lines = (self._directory / STEPB_SPOT_CHECK_FILE_NAME).read_text(encoding="utf-8")
        return tuple(SpotCheckItem.model_validate_json(line) for line in lines.splitlines())

    def write_metrics(self, report: StepBLabellingReport) -> Path:
        """Write the metrics as JSON."""
        path = self._path(STEPB_LABELLING_METRICS_FILE_NAME)
        with atomic_destination(path) as temporary:
            temporary.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return path

    def read_metrics(self) -> StepBLabellingReport:
        """Read the metrics back."""
        text = self.metrics_path.read_text(encoding="utf-8")
        return StepBLabellingReport.model_validate_json(text)

    def _path(self, name: str) -> Path:
        self._directory.mkdir(mode=PRIVATE_DIRECTORY_MODE, parents=True, exist_ok=True)
        return self._directory / name
