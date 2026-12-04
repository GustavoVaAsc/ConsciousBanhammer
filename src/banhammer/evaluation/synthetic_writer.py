"""Writing a synthetic study to a directory the `evaluation_report` stage can run from.

The directory is self-contained: the per-fold predictions, the sampling table, and a
`params.yaml` whose paths are relative to the directory, so the stage is run with that directory
as the working directory and touches nothing else.
"""

from collections.abc import Sequence
from pathlib import Path

import yaml

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.evaluation.constants import (
    EVALUATION_REPORT_SECTION,
    EVALUATION_SECTION,
    SAMPLING_FILE_NAME,
    SYNTHETIC_PAIRING_DIR,
    SYNTHETIC_PREDICTIONS_DIR,
    SYNTHETIC_REPORT_DIR,
    SYNTHETIC_RULES_DIR,
    SYNTHETIC_SAMPLING_DIR,
)
from banhammer.evaluation.prediction_store import PredictionStore
from banhammer.evaluation.report_settings import ComparisonSettings, EvaluationReportSettings
from banhammer.evaluation.settings import EvaluationSettings
from banhammer.evaluation.synthetic_predictions import SyntheticEvaluation

CORE_SECTION = "core"
RULES_SECTION = "rules"
PAIRING_SECTION = "pairing"
SEED_KEY = "seed"
OUTPUT_DIR_KEY = "output_dir"


class SyntheticWriter:
    """Writes the files of a synthetic study under one directory.

    The side tables the report also reads (the cluster of each rule and the fold of each ruleset)
    belong to the rules and pairing artifacts, whose file names this package does not know: the
    caller writes them into `rules_dir` and `pairing_dir`.
    """

    def __init__(self, directory: Path) -> None:
        """Take the directory everything is written under; it is created on `write_study`."""
        self._directory = directory

    @property
    def predictions_dir(self) -> Path:
        """Where the predictions of each model are."""
        return self._directory / SYNTHETIC_PREDICTIONS_DIR

    @property
    def sampling_dir(self) -> Path:
        """Where the sampling table is."""
        return self._directory / SYNTHETIC_SAMPLING_DIR

    @property
    def rules_dir(self) -> Path:
        """Where the caller writes the canonical clusters."""
        return self._directory / SYNTHETIC_RULES_DIR

    @property
    def pairing_dir(self) -> Path:
        """Where the caller writes the ruleset partitions."""
        return self._directory / SYNTHETIC_PAIRING_DIR

    def write_study(self, data: SyntheticEvaluation) -> None:
        """Write `<predictions>/<model>/fold_<k>/predictions.parquet` and the sampling table."""
        for model, folds in data.predictions.items():
            for fold, frame in folds.items():
                file = PredictionStore.fold_file(self.predictions_dir, model, fold)
                file.parent.mkdir(parents=True, exist_ok=True)
                frame.write_parquet(file)
        self.sampling_dir.mkdir(parents=True, exist_ok=True)
        data.sampling.write_parquet(self.sampling_dir / SAMPLING_FILE_NAME)

    def write_side_tables(
        self, data: SyntheticEvaluation, clusters_file: str, partitions_file: str
    ) -> None:
        """Write the canonical clusters and the ruleset partitions under the given file names."""
        self.rules_dir.mkdir(parents=True, exist_ok=True)
        self.pairing_dir.mkdir(parents=True, exist_ok=True)
        data.rule_clusters.write_parquet(self.rules_dir / clusters_file)
        data.ruleset_partitions.write_parquet(self.pairing_dir / partitions_file)

    def write_params(
        self, evaluation: EvaluationSettings, seed: int, models: Sequence[str]
    ) -> Path:
        """Write the `params.yaml` the stage reads: paths relative to the directory.

        The first model is compared with each of the others, and the `evaluation` section is the
        one given, so the synthetic run uses the bootstrap settings of the real one.
        """
        report = EvaluationReportSettings(
            output_dir=Path(SYNTHETIC_REPORT_DIR),
            predictions_dir=Path(SYNTHETIC_PREDICTIONS_DIR),
            sampling_dir=Path(SYNTHETIC_SAMPLING_DIR),
            models=tuple(models),
            comparisons=tuple(
                ComparisonSettings(first=models[0], second=other) for other in models[1:]
            ),
        )
        sections = {
            CORE_SECTION: {SEED_KEY: seed},
            RULES_SECTION: {OUTPUT_DIR_KEY: SYNTHETIC_RULES_DIR},
            PAIRING_SECTION: {OUTPUT_DIR_KEY: SYNTHETIC_PAIRING_DIR},
            EVALUATION_SECTION: evaluation.model_dump(mode="json"),
            EVALUATION_REPORT_SECTION: report.model_dump(mode="json"),
        }
        self._directory.mkdir(parents=True, exist_ok=True)
        path = self._directory / PARAMS_FILE_NAME
        path.write_text(yaml.safe_dump(sections, sort_keys=False), encoding="utf-8")
        return path
