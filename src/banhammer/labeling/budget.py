"""The budget stop of the judge (D24)."""

import math

from banhammer.labeling.errors import BudgetExceededError, InvalidBudgetError


class Budget:
    """A spending limit in the unit the backends report their cost in.

    The check comes before a call and the charge after it, so a call that starts under the limit
    may end above it, by at most its own cost: one unit for the local judge, a few cents for a
    paid API. `spent` is the total including what the start already held; `spent_this_run`
    is only what this instance charged.
    """

    def __init__(self, limit: float, spent: float = 0.0) -> None:
        """Start with `spent` already used of `limit`.

        Raises:
            InvalidBudgetError: `limit` is not a positive finite number, or `spent` is negative
                or not finite.
        """
        if not math.isfinite(limit) or limit <= 0:
            message = f"budget limit must be a positive finite number, got {limit}"
            raise InvalidBudgetError(message)
        if not math.isfinite(spent) or spent < 0:
            message = f"budget start must be a non-negative finite number, got {spent}"
            raise InvalidBudgetError(message)
        self._limit = limit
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
        """Return while something is left to spend.

        Raises:
            BudgetExceededError: The limit is reached.
        """
        if self._spent >= self._limit:
            message = f"judge budget spent: {self._spent:g} of {self._limit:g} units"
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
