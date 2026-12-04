from dataclasses import replace

import numpy as np
import pytest

from banhammer.evaluation import (
    SLICE_COLUMNS,
    BootstrapResult,
    ClusterBootstrap,
    Column,
    DerivedColumn,
    EvaluationData,
    Metric,
    MetricInputs,
    MetricSuite,
    MisalignedModelsError,
    OptionalColumn,
    SliceEvaluator,
    Split,
    StratifiedDraw,
    parse_frame,
)
from evaluation_frames import SETTINGS, prediction_frame, with_sampling


def rows() -> list[dict[str, object]]:
    return [
        {
            Column.RULESET_ID: f"r{index % 4}",
            Column.CHANNEL_ID: f"c{index % 8}",
            Column.GOLD_VERDICT: "V0" if index % 3 else "V1",
            Column.PRED_VERDICT: "V0" if index % 5 else "V1",
            Column.SPLIT: Split.HELD_OUT if index % 2 else Split.SEEN,
        }
        for index in range(40)
    ]


def weights() -> list[float]:
    return [1.0 + (index % 4) * 2.5 for index in range(40)]


def bootstrap() -> ClusterBootstrap:
    return ClusterBootstrap(SETTINGS, MetricSuite(SETTINGS.calibration_bins))


def estimates(frame_weights: list[float] | None) -> dict[Metric, float | None]:
    frame = prediction_frame(rows())
    if frame_weights is not None:
        frame = with_sampling(frame, weights=frame_weights)
    result = bootstrap().run({"m": parse_frame(frame)}, np.random.default_rng(0))
    return {item.metric: item.estimate for item in result.models[0].metrics}


def test_the_estimate_of_a_weighted_bootstrap_is_the_weighted_metric() -> None:
    frame = with_sampling(prediction_frame(rows()), weights=weights())
    data = parse_frame(frame)
    direct = MetricSuite(SETTINGS.calibration_bins).compute(data.inputs)
    assert estimates(weights())[Metric.ACCURACY] == pytest.approx(direct[Metric.ACCURACY])
    assert direct[Metric.ACCURACY] != pytest.approx(estimates(None)[Metric.ACCURACY])


def flatten(result: BootstrapResult) -> list[float]:
    return [
        np.nan if value is None else value
        for item in result.models[0].metrics
        for value in (item.estimate, item.lower, item.upper)
    ]


def test_a_constant_weight_changes_no_estimate_and_no_interval() -> None:
    plain = bootstrap().run({"m": parse_frame(prediction_frame(rows()))}, np.random.default_rng(3))
    constant_frame = with_sampling(prediction_frame(rows()), weights=[4.0] * 40)
    constant = bootstrap().run({"m": parse_frame(constant_frame)}, np.random.default_rng(3))
    assert flatten(constant) == pytest.approx(flatten(plain), nan_ok=True)


def test_the_weights_of_every_resampled_pair_travel_with_it() -> None:
    data = parse_frame(with_sampling(prediction_frame(rows()), weights=weights()))
    indices = np.array([3, 3, 7])
    assert data.inputs.take(indices).weights.tolist() == [weights()[3], weights()[3], weights()[7]]


def test_models_with_different_weights_are_not_comparable() -> None:
    first = parse_frame(with_sampling(prediction_frame(rows()), weights=weights()))
    second = parse_frame(prediction_frame(rows()))
    with pytest.raises(MisalignedModelsError):
        bootstrap().run({"a": first, "b": second}, np.random.default_rng(0))


def test_a_source_column_adds_one_slice_per_source_and_each_held_out_ruleset_is_a_slice() -> None:
    sources = ["discord" if index % 2 else "civil" for index in range(40)]
    frame = with_sampling(prediction_frame(rows()), weights=weights(), sources=sources)
    report = SliceEvaluator(SETTINGS, bootstrap()).evaluate(
        {"m": parse_frame(frame)}, np.random.default_rng(0)
    )
    by_column = {(item.column, item.value): item for item in report.slices}
    assert by_column[(OptionalColumn.SOURCE, "civil")].n_pairs == 20
    assert by_column[(OptionalColumn.SOURCE, "discord")].n_pairs == 20
    held_out = {value for column, value in by_column if column == DerivedColumn.HELDOUT_RULESET}
    assert held_out == {"r1", "r3"}
    assert by_column[(DerivedColumn.HELDOUT_RULESET, "r1")].n_pairs == 10


def test_a_frame_without_a_source_has_no_source_slice() -> None:
    report = SliceEvaluator(SETTINGS, bootstrap()).evaluate(
        {"m": parse_frame(prediction_frame(rows()))}, np.random.default_rng(0)
    )
    assert OptionalColumn.SOURCE not in {item.column for item in report.slices}
    assert OptionalColumn.SOURCE in SLICE_COLUMNS


class RecordingSuite(MetricSuite):
    """A suite that keeps the weights of every set of pairs the bootstrap scores."""

    def __init__(self) -> None:
        super().__init__(SETTINGS.calibration_bins)
        self.weights: list[np.ndarray] = []

    def compute(self, data: MetricInputs) -> dict[Metric, float]:
        self.weights.append(data.weights.copy())
        return super().compute(data)


N_CHECKED = 20
UNIQUE_WEIGHTS = [float(index + 1) for index in range(40)]


def weighted_data() -> EvaluationData:
    return parse_frame(with_sampling(prediction_frame(rows()), weights=UNIQUE_WEIGHTS))


def replayed_draws(data: EvaluationData, seed: int) -> list[np.ndarray]:
    draw = StratifiedDraw(data.with_complete_contrast_pairs_only(), channel_level=True)
    rng = np.random.default_rng(seed)
    return [draw.draw(rng) for _ in range(SETTINGS.n_resamples)]


def test_each_resample_of_the_bootstrap_scores_the_weights_of_the_pairs_it_drew() -> None:
    data = weighted_data()
    suite = RecordingSuite()
    ClusterBootstrap(SETTINGS, suite).run({"m": data}, np.random.default_rng(11))
    original = data.inputs.weights
    assert suite.weights[0].tolist() == original.tolist()
    drawn = suite.weights[1:]
    assert len(drawn) == SETTINGS.n_resamples
    for weights, indices in zip(drawn, replayed_draws(data, 11), strict=True):
        assert weights.tolist() == original[indices].tolist()
    assert len({tuple(weights) for weights in drawn}) > 1


def test_a_resample_scored_with_integer_weights_equals_the_same_draw_with_the_pairs_repeated() -> (
    None
):
    data = weighted_data()
    suite = MetricSuite(SETTINGS.calibration_bins)
    for indices in replayed_draws(data, 5)[:N_CHECKED]:
        weighted = suite.compute(data.inputs.take(indices))
        repeats = data.inputs.weights[indices].astype(int)
        repeated = data.inputs.take(np.repeat(indices, repeats))
        plain = suite.compute(replace(repeated, weights=np.ones(repeated.size)))
        assert weighted == pytest.approx(plain, nan_ok=True)
