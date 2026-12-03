import numpy as np
import pytest
from scipy import stats

from banhammer.evaluation import (
    AmbiguousUnitError,
    BootstrapResult,
    ClusterBootstrap,
    Column,
    EmptyEvaluationError,
    EvaluationData,
    EvaluationSettings,
    Metric,
    MetricInterval,
    MetricSuite,
    MisalignedModelsError,
    ModelPair,
    StratifiedDraw,
    UnknownModelError,
)
from evaluation_frames import SETTINGS, parsed, verdict_rows


def bootstrap(settings: EvaluationSettings = SETTINGS) -> ClusterBootstrap:
    return ClusterBootstrap(settings, MetricSuite(settings.calibration_bins))


def two_rulesets() -> list[dict[str, object]]:
    return verdict_rows(["V1"] * 6, ["V1"] * 6, "right") + verdict_rows(
        ["V1"] * 2, ["V2"] * 2, "wrong"
    )


def interval(result: BootstrapResult, metric: Metric, model: str = "m") -> MetricInterval:
    estimate = next(item for item in result.models if item.model == model)
    return next(item for item in estimate.metrics if item.metric is metric)


def test_the_same_seed_gives_the_same_result_and_another_seed_a_different_one() -> None:
    models = {"m": parsed(two_rulesets())}
    first = bootstrap().run(models, np.random.default_rng(11))
    assert first == bootstrap().run(models, np.random.default_rng(11))
    assert first != bootstrap().run(models, np.random.default_rng(12))


def test_the_estimate_is_the_metric_on_the_pairs_as_they_are() -> None:
    result = bootstrap().run({"m": parsed(two_rulesets())}, np.random.default_rng(0))
    assert interval(result, Metric.ACCURACY).estimate == pytest.approx(0.75)
    assert result.n_pairs == 8
    assert result.n_rulesets == 2
    assert result.n_resamples == SETTINGS.n_resamples
    assert result.confidence_level == SETTINGS.confidence_level


def test_resampling_is_by_ruleset_so_the_interval_spans_the_clusters_not_the_rows() -> None:
    settings = SETTINGS.model_copy(update={"n_resamples": 4000, "confidence_level": 0.95})
    result = bootstrap(settings).run({"m": parsed(two_rulesets())}, np.random.default_rng(0))
    accuracy = interval(result, Metric.ACCURACY)
    assert accuracy.lower == 0.0
    assert accuracy.upper == 1.0
    assert accuracy.n_defined == 4000


def test_the_interval_matches_scipy_when_every_ruleset_holds_one_pair() -> None:
    generator = np.random.default_rng(3)
    correct = generator.random(40) < 0.7
    rows = [
        {
            Column.RULESET_ID: f"r{index}",
            Column.GOLD_VERDICT: "V1",
            Column.PRED_VERDICT: "V1" if hit else "V2",
        }
        for index, hit in enumerate(correct)
    ]
    settings = SETTINGS.model_copy(update={"n_resamples": 4000, "confidence_level": 0.95})
    ours = interval(
        bootstrap(settings).run({"m": parsed(rows)}, np.random.default_rng(1)), Metric.ACCURACY
    )
    reference = stats.bootstrap(
        (correct.astype(float),),
        np.mean,
        n_resamples=4000,
        confidence_level=0.95,
        method="percentile",
        rng=np.random.default_rng(2),
    ).confidence_interval
    assert ours.estimate == pytest.approx(correct.mean())
    assert ours.lower == pytest.approx(reference.low, abs=0.025)
    assert ours.upper == pytest.approx(reference.high, abs=0.025)


def test_the_interval_has_the_asked_coverage_level() -> None:
    models = {"m": parsed(verdict_rows(["V1"] * 10, ["V1"] * 5 + ["V2"] * 5, "a"))}
    narrow = bootstrap(SETTINGS.model_copy(update={"confidence_level": 0.5})).run(
        models, np.random.default_rng(0)
    )
    wide = bootstrap(SETTINGS.model_copy(update={"confidence_level": 0.99})).run(
        models, np.random.default_rng(0)
    )
    low, high = interval(narrow, Metric.ACCURACY), interval(wide, Metric.ACCURACY)
    assert high.lower is not None and low.lower is not None
    assert high.upper is not None and low.upper is not None
    assert high.lower <= low.lower <= low.upper <= high.upper


def test_both_models_are_scored_on_the_same_draws_so_the_difference_is_paired() -> None:
    rows = two_rulesets()
    flipped = [
        row | {Column.PRED_VERDICT: "V3"} if row[Column.RULESET_ID] == "right" else row
        for row in rows
    ]
    models = {"good": parsed(rows), "bad": parsed(flipped)}
    result = bootstrap().run(
        models, np.random.default_rng(0), [ModelPair(first="good", second="bad")]
    )
    (difference,) = result.differences
    accuracy = next(item for item in difference.metrics if item.metric is Metric.ACCURACY)
    assert accuracy.estimate == pytest.approx(0.75 - 0.0)
    assert accuracy.lower is not None and accuracy.lower >= 0.0
    assert accuracy.upper == pytest.approx(1.0)


def test_a_model_compared_with_a_copy_of_itself_differs_by_exactly_zero() -> None:
    models = {"a": parsed(two_rulesets()), "b": parsed(two_rulesets())}
    result = bootstrap().run(models, np.random.default_rng(0), [ModelPair(first="a", second="b")])
    for item in result.differences[0].metrics:
        assert item.lower in (0.0, None)
        assert item.upper in (0.0, None)


def test_a_metric_undefined_in_some_resamples_is_summarised_over_the_others() -> None:
    rows = verdict_rows(["V3", "V3"], ["V3", "V3"], "has") + verdict_rows(
        ["V0", "V0"], ["V0", "V0"], "none"
    )
    result = bootstrap().run({"m": parsed(rows)}, np.random.default_rng(0))
    precision = interval(result, Metric.PRECISION_V3)
    assert precision.estimate == 1.0
    assert 0 < precision.n_defined < SETTINGS.n_resamples


def test_a_metric_that_is_undefined_everywhere_has_no_interval() -> None:
    result = bootstrap().run({"m": parsed(two_rulesets())}, np.random.default_rng(0))
    brier = interval(result, Metric.BRIER)
    assert (brier.estimate, brier.lower, brier.upper, brier.n_defined) == (None, None, None, 0)


def test_models_must_predict_on_the_same_pairs_in_the_same_order() -> None:
    first = parsed(verdict_rows(["V0", "V1"], ["V0", "V1"]))
    other = parsed(verdict_rows(["V0", "V1", "V2"], ["V0", "V1", "V2"]))
    with pytest.raises(MisalignedModelsError):
        bootstrap().run({"a": first, "b": other}, np.random.default_rng(0))
    swapped = first.take(np.array([1, 0]))
    with pytest.raises(MisalignedModelsError):
        bootstrap().run({"a": first, "b": swapped}, np.random.default_rng(0))


@pytest.mark.parametrize(
    "pair",
    [ModelPair(first="a", second="a"), ModelPair(first="a", second="zzz")],
)
def test_a_comparison_names_two_given_models(pair: ModelPair) -> None:
    models = {"a": parsed(two_rulesets())}
    with pytest.raises(UnknownModelError):
        bootstrap().run(models, np.random.default_rng(0), [pair])


def test_no_models_and_no_pairs_are_rejected() -> None:
    with pytest.raises(EmptyEvaluationError):
        bootstrap().run({}, np.random.default_rng(0))
    empty: EvaluationData = parsed(two_rulesets()).select(np.zeros(8, dtype=bool))
    with pytest.raises(EmptyEvaluationError):
        bootstrap().run({"m": empty}, np.random.default_rng(0))


def contrast_rows(count: int, channels: int = 3) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index in range(count):
        solved = index % 2 == 0
        channel = f"ch{index % channels}"
        rows += [
            {
                Column.CONTRAST_PAIR_ID: f"c{index}",
                Column.RULESET_ID: ruleset,
                Column.CHANNEL_ID: channel,
                Column.GOLD_VERDICT: gold,
                Column.PRED_VERDICT: pred,
            }
            for ruleset, gold, pred in (
                ("lenient", "V0", "V0"),
                ("strict", "V2", "V2" if solved else "V0"),
            )
        ]
    return rows


def test_contrast_pairs_under_two_rulesets_get_their_own_interval() -> None:
    rows = contrast_rows(8) + verdict_rows(["V1"] * 6, ["V1"] * 6, "lenient")
    result = bootstrap().run({"m": parsed(rows)}, np.random.default_rng(0))
    contrast = interval(result, Metric.CONTRAST_PAIR_ACCURACY)
    assert contrast.estimate == pytest.approx(0.5)
    assert contrast.lower is not None and contrast.upper is not None
    assert 0.0 <= contrast.lower < 0.5 < contrast.upper <= 1.0
    assert contrast.defined_share == 1.0


def test_a_contrast_pair_is_never_split_by_a_draw() -> None:
    rows = contrast_rows(8) + verdict_rows(["V1"] * 6, ["V1"] * 6, "lenient")
    data = parsed(rows)
    draw = StratifiedDraw(data, channel_level=True)
    rng = np.random.default_rng(0)
    for _ in range(200):
        drawn = draw.draw(rng)
        counts = np.bincount(drawn, minlength=data.size)
        assert (counts[0:16:2] == counts[1:16:2]).all()


def test_contrast_pairs_are_clustered_by_channel_not_by_ruleset() -> None:
    data = parsed(contrast_rows(9, channels=3))
    draw = StratifiedDraw(data, channel_level=False)
    rng = np.random.default_rng(1)
    channel_pairs = np.array([3, 3, 3])
    for _ in range(200):
        drawn = draw.draw(rng)
        per_channel = np.bincount(data.channel_codes[drawn], minlength=3) // 2
        assert (per_channel % channel_pairs == 0).all()


def test_a_contrast_pair_whose_members_lie_in_two_channels_is_refused() -> None:
    rows = contrast_rows(2)
    rows[1] = rows[1] | {Column.CHANNEL_ID: "elsewhere"}
    with pytest.raises(AmbiguousUnitError):
        bootstrap().run({"m": parsed(rows)}, np.random.default_rng(0))


def test_a_contrast_pair_missing_a_member_is_ordinary_and_the_rest_are_scored() -> None:
    data = parsed(contrast_rows(4))
    keep = np.array([True] * 6 + [False, True])
    cut = data.select(keep)
    assert cut.inputs.contrast_member.all()
    whole = cut.with_complete_contrast_pairs_only()
    assert whole.inputs.contrast_member.tolist() == [True] * 6 + [False]
    result = bootstrap().run({"m": cut}, np.random.default_rng(0))
    assert interval(result, Metric.CONTRAST_PAIR_ACCURACY).estimate == pytest.approx(2 / 3)
    assert interval(result, Metric.ACCURACY).estimate is not None


def test_models_must_agree_on_the_gold_labels_groups_and_slice_values() -> None:
    base = verdict_rows(["V0", "V1", "V2"], ["V0", "V1", "V2"])
    reference = parsed(base)
    different_gold = parsed(verdict_rows(["V0", "V1", "V3"], ["V0", "V1", "V2"]))
    different_group = parsed(
        [row | {Column.DIALECT: "aae"} if i == 0 else row for i, row in enumerate(base)]
    )
    different_slice = parsed(
        [row | {Column.LANGUAGE: "es"} if i == 0 else row for i, row in enumerate(base)]
    )
    different_rule = parsed(
        [row | {Column.GOLD_RULE: "a"} if i == 0 else row for i, row in enumerate(base)]
    )
    different_channel = parsed(
        [row | {Column.CHANNEL_ID: "other"} if i == 0 else row for i, row in enumerate(base)]
    )
    for other in (
        different_gold,
        different_group,
        different_slice,
        different_rule,
        different_channel,
    ):
        with pytest.raises(MisalignedModelsError):
            bootstrap().run({"a": reference, "b": other}, np.random.default_rng(0))


def test_models_that_differ_only_in_their_predictions_are_aligned() -> None:
    first = parsed(verdict_rows(["V0", "V1", "V2"], ["V0", "V1", "V2"]))
    second = parsed(verdict_rows(["V0", "V1", "V2"], ["V1", "V1", "V0"]))
    result = bootstrap().run({"a": first, "b": second}, np.random.default_rng(0))
    assert len(result.models) == 2


def test_an_interval_over_fewer_rulesets_than_the_minimum_is_computed_and_flagged() -> None:
    one = parsed(verdict_rows(["V1"] * 4, ["V1", "V1", "V2", "V2"], "only"))
    flagged = bootstrap().run({"m": one}, np.random.default_rng(0))
    assert flagged.few_rulesets
    assert interval(flagged, Metric.ACCURACY).lower is not None
    two = bootstrap().run({"m": parsed(two_rulesets())}, np.random.default_rng(0))
    assert not two.few_rulesets
    stricter = bootstrap(SETTINGS.model_copy(update={"min_rulesets": 3})).run(
        {"m": parsed(two_rulesets())}, np.random.default_rng(0)
    )
    assert stricter.few_rulesets


def test_the_contrast_pairs_do_not_count_as_rulesets_of_the_ordinary_stratum() -> None:
    rows = contrast_rows(6, channels=3) + verdict_rows(["V1"] * 4, ["V1"] * 4, "only")
    result = bootstrap().run({"m": parsed(rows)}, np.random.default_rng(0))
    assert result.n_rulesets == 1
    assert result.few_rulesets
    assert result.n_contrast_channels == 3


def test_a_set_of_contrast_pairs_alone_has_no_ruleset_and_is_flagged() -> None:
    result = bootstrap().run({"m": parsed(contrast_rows(6, channels=2))}, np.random.default_rng(0))
    assert result.n_rulesets == 0
    assert result.few_rulesets
    assert result.n_contrast_channels == 2


def test_a_set_without_contrast_pairs_has_no_contrast_channel() -> None:
    result = bootstrap().run({"m": parsed(two_rulesets())}, np.random.default_rng(0))
    assert result.n_contrast_channels == 0


def test_a_lone_contrast_member_counts_as_an_ordinary_pair_of_its_ruleset() -> None:
    data = parsed(contrast_rows(4))
    cut = data.select(np.arange(data.size) != data.size - 1)
    assert cut.n_rulesets == 1
    assert cut.n_contrast_channels == 3
    assert data.select(np.arange(data.size) < 2).n_contrast_channels == 1


def test_the_share_of_resamples_that_defined_a_metric_is_reported() -> None:
    rows = verdict_rows(["V3", "V3"], ["V3", "V3"], "has") + verdict_rows(
        ["V0", "V0"], ["V0", "V0"], "none"
    )
    precision = interval(
        bootstrap().run({"m": parsed(rows)}, np.random.default_rng(0)), Metric.PRECISION_V3
    )
    assert precision.defined_share == pytest.approx(precision.n_defined / SETTINGS.n_resamples)
    assert 0.0 < precision.defined_share < 1.0
    accuracy = interval(
        bootstrap().run({"m": parsed(rows)}, np.random.default_rng(0)), Metric.ACCURACY
    )
    assert accuracy.defined_share == 1.0


def channel_effect_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for ruleset in range(4):
        for channel, hit in (("good", True), ("bad", False)):
            rows += [
                {
                    Column.RULESET_ID: f"r{ruleset}",
                    Column.CHANNEL_ID: f"{channel}{ruleset}",
                    Column.GOLD_VERDICT: "V1",
                    Column.PRED_VERDICT: "V1" if hit else "V2",
                }
                for _ in range(10)
            ]
    return rows


def test_the_channel_level_widens_the_interval_when_channels_differ_and_can_be_switched_off() -> (
    None
):
    models = {"m": parsed(channel_effect_rows())}
    widths = {}
    for flag in (True, False):
        settings = SETTINGS.model_copy(update={"channel_level": flag, "n_resamples": 1000})
        result = bootstrap(settings).run(models, np.random.default_rng(0))
        accuracy = interval(result, Metric.ACCURACY)
        assert accuracy.lower is not None and accuracy.upper is not None
        assert result.channel_level is flag
        widths[flag] = accuracy.upper - accuracy.lower
    assert widths[True] > widths[False]
