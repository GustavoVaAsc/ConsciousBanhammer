"""The waits between the attempts of a judge call: fixed locally, jittered for a hosted judge."""

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from banhammer.labeling.constants import BACKOFF_MAX_EXPONENT
from banhammer.labeling.errors import JudgeError, JudgeTransientError
from banhammer.labeling.settings import OpenRouterSettings


@dataclass(frozen=True)
class BackoffDelays:
    """The seconds of a backoff: the first delay, the longest one and the longest `Retry-After`."""

    base_delay: float
    max_delay: float
    max_retry_after: float


class RetryPacer:
    """Says how long a call waits before its next attempt, and holds back every call on a 429.

    With a generator the delay after the `n`th failure is full jitter: a draw from 0 to the
    smaller of `max_delay` and `base_delay` doubled `n - 1` times, so calls that failed together
    do not retry together. Without one the delay is `base_delay`, as for the local judge. A
    server that asks for a wait is obeyed up to `max_retry_after` seconds (0 ignores it). A
    rate limit (429) also sets a deadline shared by every call of the client: a call about to
    start an attempt waits for it, so one thread's 429 pauses all of them. The generator is
    drawn from under a lock, since a `numpy` generator is not thread-safe. The sleep and the
    clock are injected, so a test waits for nothing.
    """

    def __init__(
        self,
        delays: BackoffDelays,
        rng: np.random.Generator | None,
        sleep: Callable[[float], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Take the delays, the generator of the jitter, the sleep and the clock.

        Without a `sleep` the wait is on the event given to `wait`, so it ends early when that
        event is set; a `sleep` that is given is always slept in full, as a test needs.
        """
        self._delays = delays
        self._rng = rng
        self._sleep = sleep
        self._clock = clock
        self._deadline = 0.0
        self._lock = threading.Lock()

    @classmethod
    def fixed(cls, delay: float, sleep: Callable[[float], None] | None = None) -> "RetryPacer":
        """A pacer that waits `delay` seconds between attempts, without jitter."""
        return cls(BackoffDelays(delay, delay, 0.0), None, sleep)

    @classmethod
    def hosted(
        cls,
        settings: OpenRouterSettings,
        rng: np.random.Generator,
        sleep: Callable[[float], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> "RetryPacer":
        """The pacer of one hosted client: jitter from `rng`, the delays of `openrouter`."""
        delays = BackoffDelays(
            settings.retry_delay, settings.retry_max_delay, settings.retry_after_max
        )
        return cls(delays, rng, sleep, clock)

    def delay_after(self, failures: int, failure: JudgeError) -> float:
        """The seconds to wait after the `failures`th failure, which was `failure`.

        A 429 also holds back every attempt of this client until the wait is over.
        """
        delay = self._jittered(failures)
        rate_limited = False
        if isinstance(failure, JudgeTransientError):
            rate_limited = failure.rate_limited
            if failure.retry_after is not None:
                delay = max(delay, min(failure.retry_after, self._delays.max_retry_after))
        if rate_limited:
            with self._lock:
                self._deadline = max(self._deadline, self._clock() + delay)
        return delay

    def wait(self, delay: float | None, interrupt: threading.Event) -> None:
        """Wait before an attempt: `delay` for a retry, and in any case for the shared deadline.

        `delay` is None before the first attempt of a call, which waits only when a 429 is
        holding the client back. The wait ends early when `interrupt` is set (the budget was
        halted), unless a `sleep` was given.
        """
        with self._lock:
            remaining = self._deadline - self._clock()
        if delay is None:
            if remaining > 0:
                self._pause(remaining, interrupt)
            return
        self._pause(max(delay, remaining), interrupt)

    def _pause(self, seconds: float, interrupt: threading.Event) -> None:
        if self._sleep is None:
            interrupt.wait(seconds)
        else:
            self._sleep(seconds)

    def _jittered(self, failures: int) -> float:
        if self._rng is None:
            return self._delays.base_delay
        exponent = min(failures - 1, BACKOFF_MAX_EXPONENT)
        ceiling = min(self._delays.max_delay, self._delays.base_delay * 2.0**exponent)
        with self._lock:
            return float(self._rng.uniform(0.0, ceiling))
