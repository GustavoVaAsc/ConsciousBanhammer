"""The wall-clock limit of a run, which a paid GPU needs and the code cannot read from a bill."""

import time
from collections.abc import Callable

from banhammer.models.constants import SECONDS_PER_HOUR
from banhammer.models.guard_settings import LlamaGuardSettings


class WallClock:
    """Counts the seconds since it started against two limits: one for training, one for the run.

    Training stops when `training_seconds` have passed and the rest of the run (validation,
    calibration, scoring) has until `max_seconds`. The clock is injected, so a test steps it.
    """

    def __init__(
        self,
        max_seconds: float,
        training_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Start counting now."""
        self._max_seconds = max_seconds
        self._training_seconds = training_seconds
        self._clock = clock
        self._start = clock()

    @classmethod
    def from_settings(
        cls, settings: LlamaGuardSettings, clock: Callable[[], float] = time.monotonic
    ) -> "WallClock":
        """A clock with the limits of `llama_guard.max_hours` and its scoring reserve."""
        return cls(
            settings.max_hours * SECONDS_PER_HOUR,
            settings.training_hours * SECONDS_PER_HOUR,
            clock,
        )

    @property
    def elapsed_seconds(self) -> float:
        """The seconds since the clock started."""
        return self._clock() - self._start

    @property
    def training_expired(self) -> bool:
        """Whether training must stop."""
        return self.elapsed_seconds >= self._training_seconds

    @property
    def expired(self) -> bool:
        """Whether the whole run is out of time, so no further fold may start."""
        return self.elapsed_seconds >= self._max_seconds
