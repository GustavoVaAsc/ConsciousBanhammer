"""The budget stop of the judge (D24)."""

import math

from banhammer.labeling.errors import BudgetExceededError, InvalidBudgetError


class Budget:
    """A spending limit in the unit the backends report their cost in.

    The check comes before a call and the charge after it, so a call that starts under the limit
    may end above it, by at most its own cost: one unit for the local judge, a few cents for a
    paid API. A budget in dollars sets `max_call_cost`, the most one call may cost, and no call
    starts when `spent` plus that would reach the limit, so the limit holds as a hard stop as
    long as no call costs more than that. `spent` is the total including what the start already
    held; `spent_this_run` is only what this instance charged.
    """

    def __init__(
        self, limit: float, spent: float = 0.0, max_call_cost: float = 0.0, unit: str = "units"
    ) -> None:
        """Start with `spent` already used of `limit`, keeping `max_call_cost` in reserve.

        `unit` names what the budget counts in its error message (`USD` for a paid API).

        Raises:
            InvalidBudgetError: `limit` is not a positive finite number, `spent` is negative or
                not finite, or `max_call_cost` is negative, not finite or not below `limit`.
        """
        if not math.isfinite(limit) or limit <= 0:
            message = f"budget limit must be a positive finite number, got {limit}"
            raise InvalidBudgetError(message)
        if not math.isfinite(spent) or spent < 0:
            message = f"budget start must be a non-negative finite number, got {spent}"
            raise InvalidBudgetError(message)
        if not math.isfinite(max_call_cost) or not 0 <= max_call_cost < limit:
            message = f"max_call_cost must be from 0 to below the limit, got {max_call_cost}"
            raise InvalidBudgetError(message)
        self._limit = limit
        self._max_call_cost = max_call_cost
        self._unit = unit
        self._initial = spent
        self._spent = spent

    @property
    def limit(self) -> float:
        """The most that may be spent."""
        return self._limit

    @property
    def spent(self) -> float:
        """What has been spent so far, including the start."""
        return self._spent

    @property
    def spent_this_run(self) -> float:
        """What has been charged since this budget was made."""
        return self._spent - self._initial

    def ensure_room(self) -> None:
        """Return while a call that costs at most `max_call_cost` still fits under the limit.

        Raises:
            BudgetExceededError: The limit is reached, or the next call could reach it.
        """
        if self._spent + self._max_call_cost >= self._limit:
            message = f"judge budget spent: {self._spent:g} of {self._limit:g} {self._unit}"
            if self._max_call_cost:
                message += (
                    f", with {self._max_call_cost:g} {self._unit} kept back for the next call "
                    "(the most one call may cost)"
                )
            raise BudgetExceededError(message)

    def charge(self, cost: float) -> None:
        """Add `cost` to what has been spent.

        Raises:
            InvalidBudgetError: `cost` is negative or not finite.
        """
        if not math.isfinite(cost) or cost < 0:
            message = f"a cost must be a non-negative finite number, got {cost}"
            raise InvalidBudgetError(message)
        self._spent += cost
