"""What the DVC stage `evaluation_report` does: read, evaluate, write the report and its metrics."""

import logging
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
from dvclive.live import Live

from banhammer.core.atomic_write import atomic_destination
from banhammer.evaluation.constants import EVALUATION_REPORT_FILE_NAME
from banhammer.evaluation.evaluation_runner import EvaluationRunner
from banhammer.evaluation.prediction_store import PredictionStore
from banhammer.evaluation.records import MetricInterval, ModelPair
from banhammer.evaluation.report_records import (
    ClassResult,
    EvaluationReport,
    ModelCalibration,
    ModelHeadline,
)
from banhammer.evaluation.report_settings import EvaluationReportSettings

logger = logging.getLogger(__name__)

N_PAIRS_KEY = "n_pairs"
EFFECTIVE_SAMPLE_SIZE_KEY = "effective_sample_size"


class ReportStage:
    """Runs an `EvaluationRunner` on the predictions of the configured models and writes the files.

    The report is the whole `EvaluationReport` as JSON: ids of rulesets, model and source names,
    and numbers, never message text (H12). The metrics go through DVCLive (D5), which writes them
    to `metrics.json` in the same directory: for each model the estimate of the headline verdict
    metrics, the ECE and the Brier score, and the number of pairs and the effective sample size.
    Only the summary is written, with no plots, no `dvc.yaml` and no experiment, because
    `dvc.yaml` of the pipeline declares the file and `dvc exp run` saves the experiment.
    """

    def __init__(
        self, runner: EvaluationRunner, store: PredictionStore, settings: EvaluationReportSettings
    ) -> None:
        """Take the runner, the reader of the predictions and the settings of the stage."""
        self._runner = runner
        self._store = store
        self._settings = settings

    def run(self, folds: Sequence[int], rng: np.random.Generator) -> EvaluationReport:
        """Evaluate the models on the given outer folds, write the report and return it."""
        report = self._runner.run(
            self._store.read_predictions(self._settings.models, folds),
            rng,
            sampling=self._store.read_sampling(),
            comparisons=[
                ModelPair(first=item.first, second=item.second)
                for item in self._settings.comparisons
            ],
        )
        directory = self._settings.output_dir
        directory.mkdir(parents=True, exist_ok=True)
        with atomic_destination(directory / EVALUATION_REPORT_FILE_NAME) as temporary:
            temporary.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
        logger.info("wrote %s", EVALUATION_REPORT_FILE_NAME)
        self._log_metrics(report, directory)
        return report

    def _log_metrics(self, report: EvaluationReport, directory: Path) -> None:
        with Live(str(directory), save_dvc_exp=False, dvcyaml=False) as live:
            for name, value in self._metrics(report):
                live.log_metric(name, value, plot=False)
            live.log_metric(N_PAIRS_KEY, report.n_pairs, plot=False)
            live.log_metric(
                EFFECTIVE_SAMPLE_SIZE_KEY, report.weighting.effective_sample_size, plot=False
            )

    @staticmethod
    def _metrics(report: EvaluationReport) -> Iterator[tuple[str, float]]:
        for headline in report.headline:
            intervals = _headline_intervals(headline)
            yield from _named(headline.model, intervals)
        for calibration in report.calibration:
            yield from _named(calibration.model, _calibration_intervals(calibration))


def _headline_intervals(headline: ModelHeadline) -> Iterator[MetricInterval]:
    yield headline.accuracy
    yield headline.verdict_qwk
    yield headline.macro_f1
    for result in (*headline.gate_classes, headline.v3):
        yield from _class_intervals(result)


def _class_intervals(result: ClassResult) -> Iterator[MetricInterval]:
    yield result.precision
    yield result.recall
    yield result.f1


def _calibration_intervals(calibration: ModelCalibration) -> Iterator[MetricInterval]:
    yield calibration.ece
    yield calibration.brier


def _named(model: str, intervals: Iterator[MetricInterval]) -> Iterator[tuple[str, float]]:
    for interval in intervals:
        if interval.estimate is not None:
            yield f"{model}/{interval.metric.value}", interval.estimate
