import math

import pytest

from banhammer.labeling import Budget, BudgetExceededError, InvalidBudgetError


def test_room_is_left_until_the_limit_is_reached() -> None:
    budget = Budget(limit=2)
    budget.ensure_room()
    budget.charge(1)
    budget.ensure_room()
    budget.charge(1)
    with pytest.raises(BudgetExceededError, match=r"2.* of 2"):
        budget.ensure_room()


def test_a_budget_starts_from_what_was_already_spent() -> None:
    budget = Budget(limit=5, spent=5)
    assert budget.spent == 5
    assert budget.limit == 5
    with pytest.raises(BudgetExceededError):
        budget.ensure_room()


def test_a_cost_may_overshoot_the_limit_by_one_call() -> None:
    budget = Budget(limit=1)
    budget.ensure_room()
    budget.charge(3.5)
    assert budget.spent == 3.5
    with pytest.raises(BudgetExceededError):
        budget.ensure_room()


def test_what_was_spent_in_this_run_excludes_the_start() -> None:
    budget = Budget(limit=10, spent=4)
    budget.charge(2)
    assert budget.spent == 6
    assert budget.spent_this_run == 2


@pytest.mark.parametrize("spent", [-1.0, math.nan, math.inf])
def test_a_budget_refuses_a_start_that_is_negative_or_not_finite(spent: float) -> None:
    with pytest.raises(InvalidBudgetError):
        Budget(limit=5, spent=spent)


@pytest.mark.parametrize("limit", [0.0, -1.0, math.nan, math.inf])
def test_a_budget_refuses_a_limit_that_is_not_a_positive_finite_number(limit: float) -> None:
    with pytest.raises(InvalidBudgetError):
        Budget(limit=limit)


@pytest.mark.parametrize("cost", [-1.0, math.nan, math.inf])
def test_a_charge_that_is_negative_or_not_finite_is_refused(cost: float) -> None:
    budget = Budget(limit=5)
    with pytest.raises(InvalidBudgetError):
        budget.charge(cost)
    assert budget.spent == 0
