import math
from collections.abc import Mapping, Sequence

import numpy as np

from banhammer.evaluation import (
    BootstrapResult,
    ClusterBootstrap,
    DecisionMetricSuite,
    EvaluationData,
    Metric,
    MetricInterval,
    MetricSuite,
)
from banhammer.evaluation.constants import MODEL_SYSTEM
from banhammer.evaluation.power_decisions import GAIN_COMPARISONS
from evaluation_frames import SETTINGS
from evaluation_power import design, study

DECIDED = (Metric.ACCURACY, Metric.CONTRAST_PAIR_ACCURACY)


def run(suite: MetricSuite, models: Mapping[str, EvaluationData]) -> BootstrapResult:
    return ClusterBootstrap(SETTINGS, suite).run(
        models, np.random.default_rng(4), comparisons=GAIN_COMPARISONS
    )


def interval(metrics: Sequence[MetricInterval], metric: Metric) -> MetricInterval:
    return next(item for item in metrics if item.metric is metric)


def test_the_decision_suite_gives_the_intervals_of_the_full_suite_for_the_two_metrics() -> None:
    rng = np.random.default_rng(1)
    for models in (study().contrast(design(), rng), study().held_out(design(), rng)):
        lean = run(DecisionMetricSuite(), models)
        full = run(MetricSuite(SETTINGS.calibration_bins), models)
        for metric in DECIDED:
            for lean_model, full_model in zip(lean.models, full.models, strict=True):
                assert interval(lean_model.metrics, metric) == interval(full_model.metrics, metric)
            for lean_gain, full_gain in zip(lean.differences, full.differences, strict=True):
                assert interval(lean_gain.metrics, metric) == interval(full_gain.metrics, metric)


def test_the_decision_suite_leaves_every_other_metric_undefined() -> None:
    data = study().held_out(design(), np.random.default_rng(0))[MODEL_SYSTEM]
    values = DecisionMetricSuite().compute(data.inputs)
    assert list(values) == list(Metric)
    assert not math.isnan(values[Metric.ACCURACY])
    assert all(math.isnan(value) for metric, value in values.items() if metric not in DECIDED)
