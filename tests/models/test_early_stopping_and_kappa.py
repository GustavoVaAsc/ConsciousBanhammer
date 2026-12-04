import math

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn.metrics import cohen_kappa_score

from banhammer.models.early_stopping import EarlyStopping
from banhammer.models.validation_metric import verdict_quadratic_kappa


def test_the_first_score_is_always_an_improvement() -> None:
    stopper = EarlyStopping(patience=2, min_delta=0.01)
    assert stopper.update(0.2)
    assert stopper.best_score == 0.2


def test_a_gain_smaller_than_min_delta_does_not_reset_the_patience() -> None:
    stopper = EarlyStopping(patience=2, min_delta=0.05)
    stopper.update(0.5)
    assert not stopper.update(0.52)
    assert not stopper.should_stop
    assert not stopper.update(0.53)
    assert stopper.should_stop


def test_an_improvement_resets_the_patience() -> None:
    stopper = EarlyStopping(patience=2, min_delta=0.0)
    stopper.update(0.5)
    stopper.update(0.4)
    assert stopper.update(0.6)
    assert not stopper.should_stop
    stopper.update(0.5)
    assert not stopper.should_stop


def test_an_undefined_score_never_improves_after_the_first() -> None:
    stopper = EarlyStopping(patience=1, min_delta=0.0)
    assert stopper.update(math.nan)
    assert math.isnan(stopper.best_score)
    assert stopper.update(0.1)
    assert not stopper.update(math.nan)
    assert stopper.best_score == 0.1
    assert stopper.should_stop


def test_the_quadratic_kappa_of_a_perfect_prediction_is_one() -> None:
    labels = torch.tensor([0, 1, 2, 3, 1, 0])
    assert verdict_quadratic_kappa(labels, labels) == pytest.approx(1.0)


def test_the_quadratic_kappa_matches_scikit_learn_on_a_hand_case() -> None:
    true = torch.tensor([0, 0, 1, 2, 3, 3, 1, 2])
    pred = torch.tensor([0, 1, 1, 3, 3, 2, 0, 2])
    expected = cohen_kappa_score(true.tolist(), pred.tolist(), weights="quadratic")
    assert verdict_quadratic_kappa(true, pred) == pytest.approx(expected)


def test_the_quadratic_kappa_is_undefined_when_gold_and_prediction_are_all_one_class() -> None:
    labels = torch.tensor([1, 1, 1])
    assert math.isnan(verdict_quadratic_kappa(labels, labels))
    assert verdict_quadratic_kappa(labels, torch.tensor([1, 2, 1])) == pytest.approx(0.0)


def test_the_quadratic_kappa_of_no_rows_is_undefined() -> None:
    empty = torch.tensor([], dtype=torch.long)
    assert math.isnan(verdict_quadratic_kappa(empty, empty))


@settings(max_examples=40, deadline=None)
@given(st.lists(st.tuples(st.integers(0, 3), st.integers(0, 3)), min_size=2, max_size=30))
def test_property_the_quadratic_kappa_agrees_with_scikit_learn(
    pairs: list[tuple[int, int]],
) -> None:
    true = torch.tensor([first for first, _ in pairs])
    pred = torch.tensor([second for _, second in pairs])
    ours = verdict_quadratic_kappa(true, pred)
    with_labels = cohen_kappa_score(
        true.tolist(), pred.tolist(), weights="quadratic", labels=[0, 1, 2, 3]
    )
    if math.isnan(with_labels):
        assert math.isnan(ours)
    else:
        assert ours == pytest.approx(with_labels, abs=1e-9)
