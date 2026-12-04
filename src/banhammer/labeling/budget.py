"""The budget stop of the judge (D24)."""

import math
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from fractions import Fraction

from banhammer.labeling.errors import BudgetExceededError, InvalidBudgetError


class Budget:
    """A spending limit in the unit the backends report their cost in.

    The check comes before a call and the charge after it, so a call that starts under the limit
    may end above it, by at most its own cost: one unit for the local judge, a few cents for a
    paid API. A budget in dollars sets `max_call_cost`, the most one call may cost, and no call
    starts when `spent` plus that would reach the limit, so the limit holds as a hard stop as
    long as no call costs more than that. `spent` is the total including what the start already
    held; `spent_this_run` is only what this instance charged.

    Calls in flight at once are covered by `reservation`: it takes `max_call_cost` for the call
    before it starts, under the same lock as the check, so no call starts unless the total spent
    plus every reservation outstanding plus its own stays below the limit, whatever the
    interleaving of the threads. The reservation is released when the call ends, after the
    charge, so for an instant a finished call counts twice, which can only stop a run early,
    never late. The sums and the comparison are exact on the decimal each number is written as
    (`0.7` is 7/10), so the total does not depend on the order the charges come in and 0.7 plus
    0.3 reaches 1.

    The hold covers `max_call_cost` per call, so a reply that costs more than that (which the
    hosted backend records and then stops the run for) is the one way past the limit: the
    overshoot is at most the excess of that reply for each call in flight, `concurrency` times
    the excess in all. `halt` makes that the last: once a stop of the run has been raised, no
    reservation is granted again and each is refused with that same exception, so no retry and
    no second-model call of a pair already in flight starts. A reservation refused for lack of
    room halts the budget the same way, and the halt is permanent even when that refusal was
    caused by the holds of other calls that later finish: a concurrent run can therefore stop with
    up to `concurrency - 1` times `max_call_cost` of the limit still unspent, which a rerun
    spends. A call that already holds its reservation when the budget is halted still goes out.
    `halt_event` is set on a halt, so a thread that waits to retry wakes up instead of sleeping.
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
        self._exact_limit = _exact(limit)
        self._exact_max_call_cost = _exact(max_call_cost)
        self._unit = unit
        self._initial = _exact(spent)
        self._spent = self._initial
        self._holds = 0
        self._halted: BaseException | None = None
        self._halt_event = threading.Event()
        self._lock = threading.Lock()

    @property
    def limit(self) -> float:
        """The most that may be spent."""
        return self._limit

    @property
    def spent(self) -> float:
        """What has been spent so far, including the start."""
        with self._lock:
            return float(self._spent)

    @property
    def spent_this_run(self) -> float:
        """What has been charged since this budget was made."""
        with self._lock:
            return float(self._spent - self._initial)

    @property
    def reserved(self) -> float:
        """What the calls in flight hold back: `max_call_cost` for each open reservation."""
        with self._lock:
            return self._max_call_cost * self._holds

    @property
    def halted(self) -> bool:
        """Whether a stop of the run has halted the budget, so no reservation is granted."""
        with self._lock:
            return self._halted is not None

    @property
    def halt_event(self) -> threading.Event:
        """An event set when the budget is halted, for a thread that waits to wake up on it."""
        return self._halt_event

    def halt(self, reason: BaseException) -> None:
        """Refuse every later reservation with `reason`; the first reason given is kept."""
        with self._lock:
            self._halt_locked(reason)

    def _halt_locked(self, reason: BaseException) -> None:
        if self._halted is None:
            self._halted = reason
        self._halt_event.set()

    def ensure_room(self) -> None:
        """Return while a call that costs at most `max_call_cost` still fits under the limit.

        Raises:
            BudgetExceededError: The limit is reached, or the next call, with the reservations
                already open, could reach it.
        """
        with self._lock:
            self._require_room()

    @contextmanager
    def reservation(self) -> Iterator[None]:
        """Hold `max_call_cost` for one call from before it starts until the block ends.

        The check and the hold are one step under the lock, so threads cannot both take the last
        room. Charge the call's real cost inside the block; the hold is released on leaving it,
        whether the call succeeded, failed or raised.

        Raises:
            BudgetExceededError: The call does not fit under the limit with the spent total and
                the reservations already open. Nothing is held then, and the budget is halted.
            BaseException: The reason the budget was halted with, as a refusal of every later
                reservation (the same exception object).
        """
        with self._lock:
            if self._halted is not None:
                raise self._halted
            try:
                self._require_room()
            except BudgetExceededError as refusal:
                self._halt_locked(refusal)
                raise
            self._holds += 1
        try:
            yield
        finally:
            with self._lock:
                self._holds -= 1

    def _require_room(self) -> None:
        total = self._spent + self._exact_max_call_cost * (self._holds + 1)
        if total >= self._exact_limit:
            message = f"judge budget spent: {float(self._spent):g} of {self._limit:g} {self._unit}"
            if self._holds:
                message += f", with {self._holds} calls in flight"
            if self._max_call_cost:
                message += (
                    f", with {self._max_call_cost:g} {self._unit} kept back for the next "
                    "call (the most one call may cost)"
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
        with self._lock:
            self._spent += _exact(cost)


def _exact(value: float) -> Fraction:
    return Fraction(repr(value))
