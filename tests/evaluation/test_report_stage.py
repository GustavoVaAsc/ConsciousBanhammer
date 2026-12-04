import json
from pathlib import Path

import numpy as np
import pytest

from banhammer.evaluation import (
    EVALUATION_REPORT_FILE_NAME,
    REPORT_METRICS_FILE_NAME,
    ClusterBootstrap,
    ComparisonSettings,
    EvaluationReport,
    EvaluationReportSettings,
    EvaluationRunner,
    MetricSuite,
    NoveltyLabeller,
    PredictionStore,
    ReportStage,
    SliceEvaluator,
    SyntheticPredictions,
    SyntheticWriter,
)
from evaluation_frames import SETTINGS
from evaluation_synthetic import synthetic_settings

STUDY = synthetic_settings()
FOLDS = list(range(1, STUDY.n_folds + 1))


def stage(directory: Path, *, weighted: bool = True) -> ReportStage:
    data = SyntheticPredictions(STUDY, np.random.default_rng(0)).generate()
    writer = SyntheticWriter(directory)
    writer.write_study(data)
    report_settings = EvaluationReportSettings(
        output_dir=directory / "out",
        predictions_dir=writer.predictions_dir,
        sampling_dir=writer.sampling_dir if weighted else None,
        models=tuple(model.name for model in STUDY.models),
        comparisons=(ComparisonSettings(first="model", second="flat_baseline"),),
    )
    runner = EvaluationRunner(
        SETTINGS,
        NoveltyLabeller(data.rule_clusters, data.ruleset_partitions),
        SliceEvaluator(
            SETTINGS, ClusterBootstrap(SETTINGS, MetricSuite(SETTINGS.calibration_bins))
        ),
    )
    return ReportStage(
        runner,
        PredictionStore(writer.predictions_dir, report_settings.sampling_dir),
        report_settings,
    )


@pytest.fixture(scope="module")
def written(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, EvaluationReport]:
    directory = tmp_path_factory.mktemp("report")
    report = stage(directory).run(FOLDS, np.random.default_rng(0))
    return directory / "out", report


def test_the_report_is_written_as_json_that_reads_back(
    written: tuple[Path, EvaluationReport],
) -> None:
    directory, report = written
    text = (directory / EVALUATION_REPORT_FILE_NAME).read_text(encoding="utf-8")
    assert EvaluationReport.model_validate_json(text) == report


def test_the_dvclive_metrics_hold_the_headline_and_calibration_estimates_of_each_model(
    written: tuple[Path, EvaluationReport],
) -> None:
    directory, report = written
    metrics = json.loads((directory / REPORT_METRICS_FILE_NAME).read_text(encoding="utf-8"))
    for headline in report.headline:
        logged = metrics[headline.model]
        assert logged["accuracy"] == headline.accuracy.estimate
        assert logged["recall_v3"] == headline.v3.recall.estimate
        assert logged["precision_v2_plus"] == headline.gate_classes[2].precision.estimate
    assert metrics["n_pairs"] == report.n_pairs
    assert metrics["effective_sample_size"] == report.weighting.effective_sample_size
    first = next(item for item in report.calibration if item.model == "model")
    assert metrics["model"]["ece"] == first.ece.estimate


def test_an_undefined_estimate_is_not_logged(tmp_path: Path) -> None:
    report = stage(tmp_path).run(FOLDS, np.random.default_rng(0))
    metrics = json.loads((tmp_path / "out" / REPORT_METRICS_FILE_NAME).read_text("utf-8"))
    undefined = {
        f"{item.model}/{metric.metric.value}"
        for item in report.headline
        for metric in (item.accuracy, item.v3.precision, item.v3.recall)
        if metric.estimate is None
    }
    flat = {
        f"{model}/{name}"
        for model, values in metrics.items()
        if isinstance(values, dict)
        for name in values
    }
    assert not undefined & flat


def test_a_rerun_with_the_same_generator_writes_the_same_report(tmp_path: Path) -> None:
    stage(tmp_path / "a").run(FOLDS, np.random.default_rng(5))
    stage(tmp_path / "b").run(FOLDS, np.random.default_rng(5))
    name = EVALUATION_REPORT_FILE_NAME
    assert (tmp_path / "a" / "out" / name).read_bytes() == (
        tmp_path / "b" / "out" / name
    ).read_bytes()


def test_an_unweighted_stage_has_no_source_slice(tmp_path: Path) -> None:
    report = stage(tmp_path, weighted=False).run(FOLDS, np.random.default_rng(0))
    assert not report.weighting.weighted
    assert report.weighting.sources == ()
