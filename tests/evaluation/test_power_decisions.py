import pytest

from banhammer.evaluation import (
    BootstrapResult,
    Claim,
    Metric,
    MetricInterval,
    ModelEstimate,
    PairedDifference,
    UndefinedIntervalError,
)
from banhammer.evaluation.constants import FLAT_SYSTEM, LLAMA_GUARD_SYSTEM, MODEL_SYSTEM
from banhammer.evaluation.power_decisions import GAIN_COMPARISONS, detected_claims

Bounds = tuple[float | None, float | None, float | None]


def interval(metric: Metric, bounds: Bounds) -> MetricInterval:
    estimate, lower, upper = bounds
    return MetricInterval(
        metric=metric,
        estimate=estimate,
        lower=lower,
        upper=upper,
        n_defined=100,
        defined_share=1.0,
    )


def result(
    accuracy: Bounds = (0.6, 0.5, 0.7),
    gains: tuple[Bounds, Bounds] = ((0.05, -0.1, 0.2), (0.05, -0.1, 0.2)),
    metric: Metric = Metric.ACCURACY,
) -> BootstrapResult:
    return BootstrapResult(
        n_pairs=10,
        n_rulesets=2,
        n_contrast_channels=0,
        few_rulesets=False,
        channel_level=True,
        n_resamples=100,
        confidence_level=0.95,
        models=(ModelEstimate(model=MODEL_SYSTEM, metrics=(interval(Metric.ACCURACY, accuracy),)),),
        differences=tuple(
            PairedDifference(pair=pair, metrics=(interval(metric, bounds),))
            for pair, bounds in zip(GAIN_COMPARISONS, gains, strict=True)
        ),
    )


def detected(
    held_out: BootstrapResult | None = None,
    seen: BootstrapResult | None = None,
    contrast: BootstrapResult | None = None,
) -> dict[Claim, bool]:
    return detected_claims(
        held_out or result(),
        seen or result(),
        contrast or result(metric=Metric.CONTRAST_PAIR_ACCURACY),
    )


def test_a_gain_is_detected_exactly_when_the_lower_end_of_its_interval_is_above_zero() -> None:
    held_out = result(gains=((0.05, 0.001, 0.1), (0.05, -0.001, 0.1)))
    outcome = detected(held_out=held_out)
    assert outcome[Claim.GAIN_OVER_FLAT]
    assert not outcome[Claim.GAIN_OVER_LLAMA_GUARD]


def test_a_gain_that_the_interval_puts_below_zero_is_not_detected() -> None:
    held_out = result(gains=((-0.1, -0.2, -0.05), (0.0, 0.0, 0.1)))
    outcome = detected(held_out=held_out)
    assert not outcome[Claim.GAIN_OVER_FLAT]
    assert not outcome[Claim.GAIN_OVER_LLAMA_GUARD]


def test_each_contrast_claim_reads_the_contrast_pair_accuracy_against_its_baseline() -> None:
    contrast = result(
        gains=((0.4, 0.2, 0.6), (0.2, -0.05, 0.4)), metric=Metric.CONTRAST_PAIR_ACCURACY
    )
    outcome = detected(contrast=contrast)
    assert outcome[Claim.CONTRAST_OVER_FLAT]
    assert not outcome[Claim.CONTRAST_OVER_LLAMA_GUARD]
    assert [pair.second for pair in GAIN_COMPARISONS] == [FLAT_SYSTEM, LLAMA_GUARD_SYSTEM]


@pytest.mark.parametrize(
    ("half_width", "expected"),
    [(0.14, True), (0.15, False)],
)
def test_the_gap_combines_the_two_intervals_by_the_square_root_of_the_sum_of_squares(
    half_width: float, expected: bool
) -> None:
    seen = result(accuracy=(0.80, 0.80 - half_width, 0.80 + half_width))
    held_out = result(accuracy=(0.60, 0.60 - half_width, 0.60 + half_width))
    assert detected(held_out=held_out, seen=seen)[Claim.GENERALIZATION_GAP] is expected


def test_the_gap_is_detected_in_the_direction_of_the_claim_only() -> None:
    seen = result(accuracy=(0.60, 0.59, 0.61))
    held_out = result(accuracy=(0.80, 0.79, 0.81))
    assert not detected(held_out=held_out, seen=seen)[Claim.GENERALIZATION_GAP]


def test_the_gap_uses_the_asymmetry_of_the_intervals() -> None:
    seen = result(accuracy=(0.80, 0.78, 0.99))
    held_out = result(accuracy=(0.60, 0.59, 0.61))
    assert detected(held_out=held_out, seen=seen)[Claim.GENERALIZATION_GAP]
    flipped = result(accuracy=(0.60, 0.40, 0.62))
    assert detected(held_out=flipped, seen=seen)[Claim.GENERALIZATION_GAP]
    wide_upper = result(accuracy=(0.60, 0.59, 0.80))
    assert not detected(held_out=wide_upper, seen=seen)[Claim.GENERALIZATION_GAP]


def test_an_undefined_interval_is_an_error_not_a_miss() -> None:
    with pytest.raises(UndefinedIntervalError):
        detected(held_out=result(gains=((None, None, None), (0.0, 0.0, 0.1))))
    with pytest.raises(UndefinedIntervalError):
        detected(seen=result(accuracy=(None, None, None)))
