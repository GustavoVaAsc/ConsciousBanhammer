"""Reading the per-fold predictions of each model and the sampling table from their directories."""

import logging
from collections.abc import Sequence
from pathlib import Path

import polars as pl

from banhammer.evaluation.constants import (
    FOLD_DIR_TEMPLATE,
    PREDICTIONS_FILE_NAME,
    SAMPLING_FILE_NAME,
)
from banhammer.evaluation.errors import PredictionFileError

logger = logging.getLogger(__name__)


class PredictionStore:
    """Reads what the evaluation report takes from disk; it writes nothing.

    The layout is `<predictions_dir>/<model>/fold_<k>/predictions.parquet`, the one S5 writes
    (`<model>` is `<encoder slug>/<kind>`), one file per model and outer fold, each holding the
    model's test-set predictions of that fold in the frame `parse_frame` reads, and
    `<sampling_dir>/pair_sampling.parquet` for the sampling table of D44.
    """

    def __init__(self, predictions_dir: Path, sampling_dir: Path | None) -> None:
        """Take the directory of the model directories and, if any, that of the sampling table."""
        self._predictions_dir = predictions_dir
        self._sampling_dir = sampling_dir

    @staticmethod
    def fold_file(predictions_dir: Path, model: str, fold: int) -> Path:
        """The file of one model's test-set predictions in one outer fold."""
        return predictions_dir / model / FOLD_DIR_TEMPLATE.format(fold=fold) / PREDICTIONS_FILE_NAME

    def read_predictions(
        self, models: Sequence[str], folds: Sequence[int]
    ) -> dict[str, dict[int, pl.DataFrame]]:
        """The frame of every fold of every model, by model and fold number.

        Raises:
            PredictionFileError: A file is missing or cannot be read as Parquet.
        """
        predictions = {
            model: {
                fold: self._read(self.fold_file(self._predictions_dir, model, fold))
                for fold in folds
            }
            for model in models
        }
        logger.info("read the predictions of %d model(s) in %d fold(s)", len(models), len(folds))
        return predictions

    def read_sampling(self) -> pl.DataFrame | None:
        """The sampling table, or `None` when no sampling directory is configured.

        Raises:
            PredictionFileError: The file is missing or cannot be read as Parquet.
        """
        if self._sampling_dir is None:
            return None
        return self._read(self._sampling_dir / SAMPLING_FILE_NAME)

    @staticmethod
    def _read(path: Path) -> pl.DataFrame:
        try:
            return pl.read_parquet(path)
        except (OSError, pl.exceptions.PolarsError) as error:
            message = f"{path}: cannot read predictions file: {error}"
            raise PredictionFileError(message) from error
