import numpy as np
import polars as pl
import pytest

from banhammer.evaluation import (
    ClusterBootstrap,
    Column,
    EmptyEvaluationError,
    EvaluationReport,
    EvaluationRunner,
    FairnessGroup,
    HeadlineClass,
    InvalidFrameError,
    Metric,
    MetricSuite,
    ModelPair,
    NoveltyLabeller,
    OptionalColumn,
    SliceEvaluator,
    SliceResult,
    SyntheticEvaluation,
    SyntheticPredictions,
)
from evaluation_frames import SETTINGS
from evaluation_synthetic import synthetic_settings

STUDY = synthetic_settings()
COMPARISONS = (ModelPair(first="model", second="flat_baseline"),)


def runner(settings=SETTINGS, data: SyntheticEvaluation | None = None) -> EvaluationRunner:
    data = data or study()
    labeller = NoveltyLabeller(data.rule_clusters, data.ruleset_partitions)
    suite = MetricSuite(settings.calibration_bins)
    return EvaluationRunner(
        settings, labeller, SliceEvaluator(settings, ClusterBootstrap(settings, suite))
    )


def study() -> SyntheticEvaluation:
    return SyntheticPredictions(STUDY, np.random.default_rng(0)).generate()


def evaluate(data: SyntheticEvaluation, *, weighted: bool, seed: int = 0) -> EvaluationReport:
    return runner(data=data).run(
        data.predictions,
        np.random.default_rng(seed),
        sampling=data.sampling if weighted else None,
        comparisons=COMPARISONS,
    )


@pytest.fixture(scope="module")
def data() -> SyntheticEvaluation:
    return study()


@pytest.fixture(scope="module")
def weighted(data: SyntheticEvaluation) -> EvaluationReport:
    return evaluate(data, weighted=True)


@pytest.fixture(scope="module")
def unweighted(data: SyntheticEvaluation) -> EvaluationReport:
    return evaluate(data, weighted=False)


def slice_of(report: EvaluationReport, column: str | None, value: str | None) -> SliceResult:
    return next(
        item for item in report.slices.slices if (item.column, item.value) == (column, value)
    )


def test_the_report_names_the_folds_the_models_and_counts_the_pooled_pairs_once(
    weighted: EvaluationReport, data: SyntheticEvaluation
) -> None:
    assert weighted.folds == (1, 2, 3, 4, 5)
    assert weighted.models == tuple(model.name for model in STUDY.models)
    assert weighted.n_pairs == data.sampling.height
    assert weighted.slices.slices[0].n_pairs == weighted.n_pairs


def test_every_model_has_a_headline_with_the_gate_classes_and_v3_alone(
    weighted: EvaluationReport,
) -> None:
    assert [item.model for item in weighted.headline] == list(weighted.models)
    for headline in weighted.headline:
        classes = [item.verdict_class for item in headline.gate_classes]
        assert classes == [HeadlineClass.V0, HeadlineClass.V1, HeadlineClass.V2_PLUS]
        assert headline.v3.verdict_class is HeadlineClass.V3
        assert headline.accuracy.lower is not None
        assert headline.accuracy.lower <= headline.accuracy.estimate <= headline.accuracy.upper


def test_the_v3_count_is_the_number_of_gold_v3_pairs(
    weighted: EvaluationReport, data: SyntheticEvaluation
) -> None:
    gold = pl.concat(data.predictions["model"].values())[Column.GOLD_VERDICT]
    assert weighted.headline[0].v3.n_gold == int((gold == "V3").sum())


def test_the_whole_set_result_is_the_source_of_the_headline(weighted: EvaluationReport) -> None:
    whole = slice_of(weighted, None, None).result
    assert whole is not None
    for headline, estimate in zip(weighted.headline, whole.models, strict=True):
        by_metric = {item.metric: item for item in estimate.metrics}
        assert headline.accuracy == by_metric[Metric.ACCURACY]
        assert headline.v3.recall == by_metric[Metric.RECALL_V3]


def test_the_slices_include_language_platform_novelty_split_source_and_each_heldout_ruleset(
    weighted: EvaluationReport,
) -> None:
    columns = {item.column for item in weighted.slices.slices}
    assert {
        Column.LANGUAGE,
        Column.PLATFORM,
        Column.CLUSTER_NOVELTY,
        Column.SPLIT,
        OptionalColumn.SOURCE,
        "heldout_ruleset",
    } <= columns
    held_out = [item for item in weighted.slices.slices if item.column == "heldout_ruleset"]
    assert len(held_out) == STUDY.n_rulesets
    novelty = {
        item.value for item in weighted.slices.slices if item.column == Column.CLUSTER_NOVELTY
    }
    assert novelty == {"new_cluster", "seen_cluster"}


def test_the_new_cluster_pairs_are_counted_per_fold(weighted: EvaluationReport) -> None:
    assert [item.fold for item in weighted.new_cluster_pairs] == list(weighted.folds)
    assert sum(item.n_new_cluster_pairs for item in weighted.new_cluster_pairs) > 0


def test_the_fairness_section_has_both_gaps_for_each_model(weighted: EvaluationReport) -> None:
    pairs = {(item.model, item.group) for item in weighted.fairness}
    assert pairs == {(name, group) for name in weighted.models for group in FairnessGroup}


def test_the_calibration_section_has_the_reliability_bins_of_the_settings(
    weighted: EvaluationReport,
) -> None:
    for calibration in weighted.calibration:
        assert len(calibration.bins) == SETTINGS.calibration_bins
        assert calibration.ece.estimate is not None
        assert calibration.n_scored == weighted.n_pairs


def test_the_comparisons_are_paired_differences_of_the_whole_set(
    weighted: EvaluationReport,
) -> None:
    whole = slice_of(weighted, None, None).result
    assert whole is not None
    assert [item.pair for item in whole.differences] == list(COMPARISONS)


def test_the_weighted_report_has_a_source_slice_and_an_effective_sample_size_below_the_pairs(
    weighted: EvaluationReport, unweighted: EvaluationReport
) -> None:
    assert weighted.weighting.weighted
    assert {item.source for item in weighted.weighting.sources} == {
        source.name for source in STUDY.sources
    }
    assert weighted.weighting.effective_sample_size < weighted.n_pairs
    assert not unweighted.weighting.weighted
    assert unweighted.weighting.sources == ()
    assert slice_of(weighted, OptionalColumn.SOURCE, "discord_mined").n_pairs > 0
    assert OptionalColumn.SOURCE not in {item.column for item in unweighted.slices.slices}


def test_importance_weights_raise_the_estimated_v0_prevalence_above_the_mined_heavy_sample(
    weighted: EvaluationReport, unweighted: EvaluationReport
) -> None:
    def prevalence(report: EvaluationReport) -> float:
        whole = slice_of(report, None, None).result
        assert whole is not None
        item = next(i for i in whole.models[0].metrics if i.metric is Metric.V0_PREVALENCE)
        assert item.estimate is not None
        return item.estimate

    assert prevalence(weighted) > prevalence(unweighted) + 0.05


def test_inclusion_probabilities_of_one_leave_every_estimate_unchanged(
    data: SyntheticEvaluation, unweighted: EvaluationReport
) -> None:
    sampling = data.sampling.with_columns(pl.lit(1.0).alias("inclusion_probability"))
    same = runner(data=data).run(
        data.predictions, np.random.default_rng(0), sampling=sampling, comparisons=COMPARISONS
    )
    assert same.headline == unweighted.headline
    assert same.fairness == unweighted.fairness
    assert same.calibration == unweighted.calibration
    assert not same.weighting.weighted


def test_a_rerun_with_the_same_generator_gives_the_same_report(
    data: SyntheticEvaluation, weighted: EvaluationReport
) -> None:
    assert evaluate(data, weighted=True, seed=0) == weighted
    assert evaluate(data, weighted=True, seed=1) != weighted


def test_the_report_survives_json_and_holds_no_pair_id(
    weighted: EvaluationReport, data: SyntheticEvaluation
) -> None:
    text = weighted.model_dump_json()
    assert EvaluationReport.model_validate_json(text) == weighted
    assert not any(pair_id in text for pair_id in data.sampling["pair_id"].head(50))


def test_a_pair_without_a_sampling_row_is_rejected(data: SyntheticEvaluation) -> None:
    with pytest.raises(InvalidFrameError, match="no row in the sampling table"):
        runner(data=data).run(
            data.predictions, np.random.default_rng(0), sampling=data.sampling.head(10)
        )


def test_no_models_are_rejected(data: SyntheticEvaluation) -> None:
    with pytest.raises(EmptyEvaluationError):
        runner(data=data).run({}, np.random.default_rng(0))


def test_a_set_smaller_than_the_slice_minimum_is_rejected(data: SyntheticEvaluation) -> None:
    few = {name: {1: folds[1].head(2)} for name, folds in data.predictions.items()}
    with pytest.raises(EmptyEvaluationError, match="min_slice_size"):
        runner(data=data).run(few, np.random.default_rng(0))
