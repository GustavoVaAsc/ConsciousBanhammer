"""The files of one fold's directory: checkpoint, predictions, calibration, report, metrics."""

from pathlib import Path

import polars as pl

from banhammer.core.atomic_write import atomic_destination
from banhammer.models.constants import (
    CALIBRATION_FILE_NAME,
    CHECKPOINT_FILE_NAME,
    FOLD_DIRECTORY_TEMPLATE,
    FOLD_REPORT_FILE_NAME,
    PREDICTIONS_FILE_NAME,
)
from banhammer.models.records import ModelsRecord


class FoldArtifacts:
    """Names and writes what a fold leaves behind in `<output_dir>/fold_<k>/`.

    The directory also receives the DVCLive files (`metrics.json` and `plots/`), so one directory
    holds all the outputs of one fold, which is what a `foreach` stage over the folds declares as
    its out. Files are written atomically.
    """

    def __init__(self, output_dir: Path, fold: int) -> None:
        """Name the directory of `fold` under `output_dir`; it is created by `prepare`."""
        self.directory = output_dir / FOLD_DIRECTORY_TEMPLATE.format(fold=fold)

    @property
    def checkpoint_path(self) -> Path:
        """Where the safetensors checkpoint of the best epoch goes."""
        return self.directory / CHECKPOINT_FILE_NAME

    def prepare(self) -> None:
        """Create the directory of the fold."""
        self.directory.mkdir(parents=True, exist_ok=True)

    def write_predictions(self, frame: pl.DataFrame) -> None:
        """Write the predictions of the test rows as Parquet, the file the evaluation reads."""
        with atomic_destination(self.directory / PREDICTIONS_FILE_NAME) as temporary:
            frame.write_parquet(temporary)

    def write_calibration(self, calibration: ModelsRecord) -> None:
        """Write the temperature and the fit that gave it as JSON."""
        self._write_json(CALIBRATION_FILE_NAME, calibration)

    def write_report(self, report: ModelsRecord) -> None:
        """Write the report of the fold as JSON."""
        self._write_json(FOLD_REPORT_FILE_NAME, report)

    def _write_json(self, name: str, record: ModelsRecord) -> None:
        with atomic_destination(self.directory / name) as temporary:
            temporary.write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")
