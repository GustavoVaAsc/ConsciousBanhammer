import numpy as np
import polars as pl
import pytest

from banhammer.evaluation import (
    SLICE_COLUMNS,
    BootstrapResult,
    ClusterBootstrap,
    Column,
    EmptyEvaluationError,
    EvaluationSettings,
    Metric,
    MetricSuite,
    ModelPair,
    SliceEvaluator,
    SliceReport,
    SliceResult,
    parse_frame,
)
from evaluation_frames import SETTINGS, parsed, prediction_frame, with_sampling


def bootstrap_result() -> BootstrapResult:
    return BootstrapResult(
        n_pairs=1,
        n_rulesets=1,
        n_contrast_channels=0,
        few_rulesets=True,
        channel_level=True,
        n_resamples=1,
        confidence_level=0.9,
        models=(),
        differences=(),
    )


BOOTSTRAP_RESULT = bootstrap_result()


def evaluator(settings: EvaluationSettings = SETTINGS) -> SliceEvaluator:
    suite = MetricSuite(settings.calibration_bins)
    return SliceEvaluator(settings, ClusterBootstrap(settings, suite))


def rows() -> list[dict[str, object]]:
    english = [
        {
            Column.RULESET_ID: f"en{index % 2}",
            Column.LANGUAGE: "en",
            Column.SPLIT: "held_out" if index % 2 else "seen",
            Column.RULE_TYPE: "harm" if index < 4 else None,
            Column.GOLD_VERDICT: "V1",
            Column.PRED_VERDICT: "V1" if index % 3 else "V2",
        }
        for index in range(8)
    ]
    spanish = [
        {
            Column.RULESET_ID: "es0",
            Column.LANGUAGE: "es",
            Column.PLATFORM: "reddit",
            Column.SPLIT: "held_out",
            Column.GOLD_VERDICT: "V0",
            Column.PRED_VERDICT: "V0",
        }
        for _ in range(2)
    ]
    return english + spanish


def find(report: SliceReport, column: Column | None, value: str | None) -> SliceResult:
    return next(item for item in report.slices if (item.column, item.value) == (column, value))


def report(settings: EvaluationSettings = SETTINGS) -> SliceReport:
    return evaluator(settings).evaluate({"m": parsed(rows())}, np.random.default_rng(0))


def test_the_whole_set_comes_first_and_holds_every_pair() -> None:
    first = report().slices[0]
    assert (first.column, first.value, first.n_pairs, first.n_rulesets) == (None, None, 10, 3)
    assert first.result is not None
    assert first.result.n_pairs == 10


def test_each_value_of_a_slice_column_is_a_slice_with_its_size() -> None:
    result = report()
    assert find(result, Column.LANGUAGE, "en").n_pairs == 8
    assert find(result, Column.LANGUAGE, "es").n_pairs == 2
    assert find(result, Column.PLATFORM, "discord").n_pairs == 8
    assert find(result, Column.SPLIT, "held_out").n_pairs == 6
    assert find(result, Column.SPLIT, "seen").n_pairs == 4
    assert find(result, Column.SPLIT, "held_out").n_rulesets == 2


def test_a_null_puts_a_pair_in_no_slice_of_that_column() -> None:
    result = report()
    assert find(result, Column.RULE_TYPE, "harm").n_pairs == 4
    assert sum(item.n_pairs for item in result.slices if item.column == Column.RULE_TYPE) == 4
    assert not any(item.column == Column.IDENTITY_GROUP for item in result.slices)


def test_a_slice_below_the_minimum_is_reported_as_too_small_and_not_computed() -> None:
    small = find(report(), Column.LANGUAGE, "es")
    assert small.too_small
    assert small.result is None
    assert small.n_pairs == 2
    assert not find(report(), Column.LANGUAGE, "en").too_small


def test_the_minimum_is_the_setting_and_a_slice_of_exactly_that_size_is_computed() -> None:
    at_minimum = report(SETTINGS.model_copy(update={"min_slice_size": 2}))
    assert not find(at_minimum, Column.LANGUAGE, "es").too_small
    assert find(at_minimum, Column.LANGUAGE, "es").result is not None
    assert at_minimum.min_slice_size == 2


def test_a_slice_metric_is_the_metric_on_its_own_pairs() -> None:
    result = find(report(), Column.LANGUAGE, "en").result
    assert result is not None
    accuracy = next(item for item in result.models[0].metrics if item.metric is Metric.ACCURACY)
    assert accuracy.estimate == pytest.approx(5 / 8)


def test_the_comparisons_are_bootstrapped_in_every_computed_slice() -> None:
    models = {"a": parsed(rows()), "b": parsed(rows())}
    result = evaluator().evaluate(
        models, np.random.default_rng(0), [ModelPair(first="a", second="b")]
    )
    computed = [item.result for item in result.slices if item.result is not None]
    assert computed
    assert all(len(item.differences) == 1 for item in computed)


def contrast_slice_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index in range(4):
        for ruleset, split, gold in (("lenient", "seen", "V0"), ("strict", "held_out", "V2")):
            rows.append(
                {
                    Column.CONTRAST_PAIR_ID: f"c{index}",
                    Column.RULESET_ID: ruleset,
                    Column.SPLIT: split,
                    Column.GOLD_VERDICT: gold,
                    Column.PRED_VERDICT: gold if index % 2 == 0 or gold == "V0" else "V0",
                }
            )
    return rows


def metric(result: SliceResult, name: Metric) -> float | None:
    assert result.result is not None
    return next(item for item in result.result.models[0].metrics if item.metric is name).estimate


def test_a_slice_by_a_ruleset_attribute_scores_only_the_contrast_pairs_that_are_whole() -> None:
    report_ = evaluator().evaluate({"m": parsed(contrast_slice_rows())}, np.random.default_rng(0))
    assert metric(report_.slices[0], Metric.CONTRAST_PAIR_ACCURACY) == pytest.approx(0.5)
    held_out = find(report_, Column.SPLIT, "held_out")
    assert held_out.n_pairs == 4
    assert metric(held_out, Metric.CONTRAST_PAIR_ACCURACY) is None
    assert metric(held_out, Metric.ACCURACY) == pytest.approx(0.5)


def test_a_slice_that_keeps_both_members_scores_the_contrast_pairs() -> None:
    rows = [
        row | {Column.LANGUAGE: "es"} if i < 4 else row
        for i, row in enumerate(contrast_slice_rows())
    ]
    report_ = evaluator().evaluate({"m": parsed(rows)}, np.random.default_rng(0))
    spanish = find(report_, Column.LANGUAGE, "es")
    assert spanish.n_pairs == 4
    assert metric(spanish, Metric.CONTRAST_PAIR_ACCURACY) == pytest.approx(0.5)


def test_the_report_is_reproducible_under_a_seed() -> None:
    models = {"m": parsed(rows())}
    first = evaluator().evaluate(models, np.random.default_rng(4))
    assert first == evaluator().evaluate(models, np.random.default_rng(4))
    assert first != evaluator().evaluate(models, np.random.default_rng(5))


def test_the_fairness_groups_are_slices_with_their_own_metrics() -> None:
    fairness = [
        {
            Column.IDENTITY_GROUP: group,
            Column.PRED_VERDICT: "V1" if group == "identity_mention" and index < 2 else "V0",
            Column.RULESET_ID: f"r{index % 2}",
        }
        for group in ("identity_mention", "neutral")
        for index in range(4)
    ]
    result = evaluator().evaluate({"m": parsed(fairness)}, np.random.default_rng(0))
    mention = find(result, Column.IDENTITY_GROUP, "identity_mention")
    whole = result.slices[0].result
    assert mention.n_pairs == 4
    assert whole is not None
    gap = next(item for item in whole.models[0].metrics if item.metric is Metric.FPR_GAP_IDENTITY)
    assert gap.estimate == pytest.approx(0.5)


def test_slices_follow_the_slice_columns_in_order() -> None:
    columns = [item.column for item in report().slices]
    ordered = [column for column in columns if column is not None]
    assert ordered == sorted(ordered, key=SLICE_COLUMNS.index)


def test_no_models_are_rejected() -> None:
    with pytest.raises(EmptyEvaluationError):
        evaluator().evaluate({}, np.random.default_rng(0))


@pytest.mark.parametrize(("too_small", "result"), [(True, BOOTSTRAP_RESULT), (False, None)])
def test_a_slice_has_a_result_exactly_when_it_is_not_too_small(
    too_small: bool, result: BootstrapResult | None
) -> None:
    with pytest.raises(ValueError, match="exactly when"):
        SliceResult(
            column=None,
            value=None,
            n_pairs=1,
            effective_sample_size=1.0,
            n_rulesets=1,
            n_contrast_channels=0,
            too_small=too_small,
            result=result,
        )


def weighted_rows(heavy: float) -> pl.DataFrame:
    frame = prediction_frame(
        [
            {Column.RULESET_ID: f"r{index % 3}", Column.LANGUAGE: "en" if index < 8 else "es"}
            for index in range(14)
        ]
    )
    weights = [heavy if index == 0 else 1.0 for index in range(14)]
    return with_sampling(frame, weights=weights)


def test_every_slice_reports_its_effective_sample_size_which_is_its_pairs_when_unweighted() -> None:
    for item in report().slices:
        assert item.effective_sample_size == pytest.approx(item.n_pairs)


def test_a_slice_whose_weight_sits_on_few_pairs_is_too_small_though_it_has_many_pairs() -> None:
    settings = SETTINGS.model_copy(update={"min_slice_size": 5})
    result = evaluator(settings).evaluate(
        {"m": parse_frame(weighted_rows(heavy=1000.0))}, np.random.default_rng(0)
    )
    english = find(result, Column.LANGUAGE, "en")
    assert english.n_pairs == 8
    assert english.effective_sample_size == pytest.approx(1007**2 / (1000**2 + 7))
    assert english.too_small
    assert english.result is None
    spanish = find(result, Column.LANGUAGE, "es")
    assert (spanish.n_pairs, spanish.too_small) == (6, False)


def test_a_slice_with_even_weights_is_judged_on_its_pairs() -> None:
    settings = SETTINGS.model_copy(update={"min_slice_size": 5})
    result = evaluator(settings).evaluate(
        {"m": parse_frame(weighted_rows(heavy=1.0))}, np.random.default_rng(0)
    )
    assert not find(result, Column.LANGUAGE, "en").too_small
