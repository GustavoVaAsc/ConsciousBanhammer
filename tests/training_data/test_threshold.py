import pytest

from banhammer.core.constants import Verdict
from banhammer.training_data import (
    LeftOutReason,
    TrainingDataBuildError,
    TrainingDataSettings,
)
from training_data_scenario import (
    build_inputs,
    default_labels,
    failed_lead_label,
    human_label,
    make_builder,
    pair_id,
)

PAIRS = 18
FAILED = [pair_id("alpha", 1, 1), pair_id("beta", 2, 1)]


def labels_with_failures(count: int) -> dict:
    failed = {pair: failed_lead_label(pair, ("alpha-01",)) for pair in FAILED[:count]}
    return default_labels() | failed


def builder(fraction: float):
    return make_builder(TrainingDataSettings(max_unlabelled_fraction=fraction))


def test_a_share_just_under_the_limit_builds_and_is_reported() -> None:
    built = builder(2.5 / PAIRS).build(build_inputs(labels=labels_with_failures(2)))
    assert built.report.unlabelled_fraction == pytest.approx(2 / PAIRS)
    assert built.report.left_out[LeftOutReason.LEAD_FAILED.value].pairs == 2


def test_a_share_at_the_limit_builds() -> None:
    built = builder(2 / PAIRS).build(build_inputs(labels=labels_with_failures(2)))
    assert built.report.unlabelled_fraction == pytest.approx(2 / PAIRS)


def test_a_share_over_the_limit_stops_the_build_with_the_counts() -> None:
    with pytest.raises(TrainingDataBuildError, match=r"2 of 18 pairs are unlabelled"):
        builder(1.5 / PAIRS).build(build_inputs(labels=labels_with_failures(2)))


def test_no_unlabelled_pair_has_a_fraction_of_zero_even_at_a_zero_limit() -> None:
    built = builder(0.0).build(build_inputs())
    assert built.report.unlabelled_fraction == 0


def test_the_owner_label_of_a_failed_pair_does_not_count_as_unlabelled() -> None:
    human = {FAILED[0]: human_label(FAILED[0], Verdict.V0, 0)}
    built = builder(0.0).build(build_inputs(labels=labels_with_failures(1), human=human))
    assert built.report.unlabelled_fraction == 0


def test_the_limit_is_a_share_between_zero_and_one() -> None:
    with pytest.raises(ValueError, match="max_unlabelled_fraction"):
        TrainingDataSettings(max_unlabelled_fraction=1.5)
