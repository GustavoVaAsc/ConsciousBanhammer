import math
import threading
import time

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


def test_a_reserve_stops_the_run_before_the_call_that_could_reach_the_limit() -> None:
    budget = Budget(limit=1.0, max_call_cost=0.4)
    budget.ensure_room()
    budget.charge(0.5)
    budget.ensure_room()
    budget.charge(0.15)
    with pytest.raises(BudgetExceededError):
        budget.ensure_room()
    assert budget.spent == pytest.approx(0.65)


def test_a_reserve_counts_what_the_start_already_spent() -> None:
    with pytest.raises(BudgetExceededError):
        Budget(limit=1.0, spent=0.7, max_call_cost=0.3).ensure_room()


@pytest.mark.parametrize("reserve", [-0.1, math.inf, math.nan, 1.0, 2.0])
def test_a_reserve_must_be_a_finite_number_below_the_limit(reserve: float) -> None:
    with pytest.raises(InvalidBudgetError, match="max_call_cost"):
        Budget(limit=1.0, max_call_cost=reserve)


def test_the_stop_message_of_a_dollar_budget_names_the_unit_and_the_reserve() -> None:
    budget = Budget(limit=1.0, spent=0.7, max_call_cost=0.3, unit="USD")
    with pytest.raises(BudgetExceededError, match=r"0\.7 of 1 USD.*0\.3 USD kept back"):
        budget.ensure_room()


def test_the_stop_message_without_a_reserve_counts_units() -> None:
    budget = Budget(limit=1.0, spent=1.0)
    with pytest.raises(BudgetExceededError, match="1 of 1 units") as error:
        budget.ensure_room()
    assert "kept back" not in str(error.value)


def test_a_reservation_keeps_room_for_the_calls_in_flight() -> None:
    budget = Budget(limit=1.0, max_call_cost=0.4, unit="USD")
    with budget.reservation(), budget.reservation():
        assert budget.reserved == pytest.approx(0.8)
        with pytest.raises(BudgetExceededError, match="kept back"), budget.reservation():
            pytest.fail("a third call could take the total to the limit")
        assert budget.reserved == pytest.approx(0.8)


def test_a_reservation_counts_what_the_start_already_spent() -> None:
    budget = Budget(limit=1.0, spent=0.5, max_call_cost=0.2, unit="USD")
    with (
        budget.reservation(),
        budget.reservation(),
        pytest.raises(BudgetExceededError),
        budget.reservation(),
    ):
        pytest.fail("0.5 spent and 0.4 held leave no room for another 0.2")


def test_a_reservation_is_released_when_the_call_succeeds() -> None:
    budget = Budget(limit=1.0, max_call_cost=0.4, unit="USD")
    with budget.reservation():
        budget.charge(0.1)
    assert budget.reserved == 0
    assert budget.spent == pytest.approx(0.1)
    with budget.reservation(), budget.reservation():
        assert budget.reserved == pytest.approx(0.8)


def test_a_reservation_is_released_when_the_call_raises() -> None:
    budget = Budget(limit=1.0, max_call_cost=0.4, unit="USD")
    with pytest.raises(ZeroDivisionError), budget.reservation():
        raise ZeroDivisionError
    assert budget.reserved == 0
    assert budget.spent == 0


def test_a_reservation_is_released_when_nothing_was_charged() -> None:
    budget = Budget(limit=1.0, max_call_cost=0.4, unit="USD")
    with budget.reservation():
        pass
    assert (budget.reserved, budget.spent) == (0, 0)


def test_a_refused_reservation_holds_nothing() -> None:
    budget = Budget(limit=1.0, spent=0.7, max_call_cost=0.3, unit="USD")
    with pytest.raises(BudgetExceededError), budget.reservation():
        pytest.fail("the call does not fit")
    assert budget.reserved == 0


def test_ensure_room_counts_the_reservations_too() -> None:
    budget = Budget(limit=1.0, max_call_cost=0.4, unit="USD")
    with budget.reservation(), budget.reservation(), pytest.raises(BudgetExceededError):
        budget.ensure_room()


def test_a_budget_without_a_reserve_reserves_nothing() -> None:
    budget = Budget(limit=2)
    with budget.reservation(), budget.reservation(), budget.reservation():
        assert budget.reserved == 0


def test_concurrent_reservations_never_exceed_the_limit() -> None:
    allowed = 5
    budget = Budget(limit=0.26, max_call_cost=0.05, unit="USD")
    threads = 24
    arrived = threading.Barrier(threads)
    release = threading.Event()
    lock = threading.Lock()
    started: list[int] = []
    refused: list[int] = []

    def call(number: int) -> None:
        arrived.wait(timeout=5)
        try:
            with budget.reservation():
                with lock:
                    started.append(number)
                release.wait(timeout=5)
        except BudgetExceededError:
            with lock:
                refused.append(number)

    workers = [threading.Thread(target=call, args=(number,)) for number in range(threads)]
    for worker in workers:
        worker.start()
    deadline = time.monotonic() + 5
    while len(started) + len(refused) < threads and time.monotonic() < deadline:
        time.sleep(0.001)
    assert len(started) == allowed
    assert budget.reserved == pytest.approx(allowed * 0.05)
    release.set()
    for worker in workers:
        worker.join(timeout=5)
    assert len(refused) == threads - allowed
    assert budget.reserved == 0


def test_the_spent_total_does_not_depend_on_the_order_of_the_charges() -> None:
    costs = [0.1, 0.2, 0.3, 1e-9, 0.7, 1e-12, 0.0123456789]
    forward, backward = Budget(limit=100), Budget(limit=100, spent=0.25)
    for cost in costs:
        forward.charge(cost)
    for cost in reversed(costs):
        backward.charge(cost)
    assert forward.spent_this_run == backward.spent_this_run
    assert forward.spent_this_run == pytest.approx(sum(costs))


def test_a_reservation_refused_for_lack_of_room_halts_the_budget() -> None:
    budget = Budget(limit=1.0, max_call_cost=0.4, unit="USD")
    with budget.reservation(), budget.reservation():
        assert not budget.halted
        with pytest.raises(BudgetExceededError) as refusal, budget.reservation():
            pytest.fail("a third call does not fit")
    assert budget.halted
    with pytest.raises(BudgetExceededError) as later, budget.reservation():
        pytest.fail("the budget is halted, though the two calls are over")
    assert later.value is refusal.value
    assert budget.reserved == 0


def test_a_halted_budget_refuses_every_reservation_with_the_reason_it_was_halted_with() -> None:
    budget = Budget(limit=100.0, max_call_cost=0.4, unit="USD")
    reason = InvalidBudgetError("a reply stopped the run")
    budget.halt(reason)
    budget.halt(InvalidBudgetError("a second reason is not kept"))
    with pytest.raises(InvalidBudgetError, match="stopped the run") as raised, budget.reservation():
        pytest.fail("no call may start")
    assert raised.value is reason
    budget.ensure_room()
    budget.charge(1.0)
    assert budget.spent == 1.0


def test_the_room_is_compared_on_the_decimals_not_on_their_binary_floats() -> None:
    budget = Budget(limit=1.0, spent=0.7, max_call_cost=0.3, unit="USD")
    with pytest.raises(BudgetExceededError), budget.reservation():
        pytest.fail("0.7 plus 0.3 reaches 1.0")
    roomy = Budget(limit=1.0, spent=0.6, max_call_cost=0.3, unit="USD")
    with roomy.reservation():
        assert roomy.reserved == pytest.approx(0.3)
