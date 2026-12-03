"""When a claim counts as detected: the rules of proposal 7.7 applied to bootstrap results.

Functional module: stateless rules over the records of `ClusterBootstrap`, with no collaborator.

A claim is detected when the lower end of the percentile interval of the claimed difference lies
above 0, the "CI excludes 0" of proposal 7.7 in the claimed direction.
"""

from collections.abc import Sequence
from math import hypot
from typing import NamedTuple

from banhammer.evaluation.constants import (
    FLAT_SYSTEM,
    LLAMA_GUARD_SYSTEM,
    MODEL_SYSTEM,
    Claim,
    Metric,
)
from banhammer.evaluation.errors import UndefinedIntervalError
from banhammer.evaluation.records import BootstrapResult, MetricInterval, ModelPair

GAIN_COMPARISONS: tuple[ModelPair, ...] = (
    ModelPair(first=MODEL_SYSTEM, second=FLAT_SYSTEM),
    ModelPair(first=MODEL_SYSTEM, second=LLAMA_GUARD_SYSTEM),
)


class _Bounds(NamedTuple):
    estimate: float
    lower: float
    upper: float


def detected_claims(
    held_out: BootstrapResult, seen: BootstrapResult, contrast: BootstrapResult
) -> dict[Claim, bool]:
    """Which claims the bootstrap results of one synthetic study detect.

    Args:
        held_out: The model and both baselines on the held-out pairs, with `GAIN_COMPARISONS`.
        seen: The model on the seen pairs.
        contrast: The model and both baselines on the contrast pairs, with `GAIN_COMPARISONS`.

    Raises:
        UndefinedIntervalError: A metric the claims rest on has no interval.
    """
    return {
        Claim.GAIN_OVER_FLAT: _gain_detected(held_out, FLAT_SYSTEM, Metric.ACCURACY),
        Claim.GAIN_OVER_LLAMA_GUARD: _gain_detected(held_out, LLAMA_GUARD_SYSTEM, Metric.ACCURACY),
        Claim.GENERALIZATION_GAP: _gap_lower_bound(seen, held_out) > 0.0,
        Claim.CONTRAST_OVER_FLAT: _gain_detected(
            contrast, FLAT_SYSTEM, Metric.CONTRAST_PAIR_ACCURACY
        ),
        Claim.CONTRAST_OVER_LLAMA_GUARD: _gain_detected(
            contrast, LLAMA_GUARD_SYSTEM, Metric.CONTRAST_PAIR_ACCURACY
        ),
    }


def _gain_detected(result: BootstrapResult, baseline: str, metric: Metric) -> bool:
    pair = ModelPair(first=MODEL_SYSTEM, second=baseline)
    difference = next(item for item in result.differences if item.pair == pair)
    lower = _find(difference.metrics, metric).lower
    if lower is None:
        message = f"the difference of {metric} has no interval"
        raise UndefinedIntervalError(message)
    return lower > 0.0


def _gap_lower_bound(seen: BootstrapResult, held_out: BootstrapResult) -> float:
    """Lower end of the interval of the model accuracy on seen minus that on held-out pairs.

    The two slices hold different rulesets, so their estimates are independent and the interval
    of the difference is built from the two percentile intervals, not from a joint draw: the
    square-root-of-sum-of-squares combination of Zou and Donner (2008), also called MOVER, which
    keeps the asymmetry of each interval.
    """
    on_seen = _model_accuracy(seen)
    on_held_out = _model_accuracy(held_out)
    gap = on_seen.estimate - on_held_out.estimate
    return gap - hypot(on_seen.estimate - on_seen.lower, on_held_out.upper - on_held_out.estimate)


def _model_accuracy(result: BootstrapResult) -> _Bounds:
    estimate = next(item for item in result.models if item.model == MODEL_SYSTEM)
    interval = _find(estimate.metrics, Metric.ACCURACY)
    if interval.estimate is None or interval.lower is None or interval.upper is None:
        message = "the model accuracy has no interval"
        raise UndefinedIntervalError(message)
    return _Bounds(interval.estimate, interval.lower, interval.upper)


def _find(metrics: Sequence[MetricInterval], metric: Metric) -> MetricInterval:
    return next(item for item in metrics if item.metric is metric)
