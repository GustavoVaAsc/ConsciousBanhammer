import threading

import numpy as np
import pytest

from banhammer.labeling import (
    BackoffDelays,
    JudgeResponseError,
    JudgeTransientError,
    RetryPacer,
)
from openrouter_double import openrouter_settings


class Clock:
    def __init__(self) -> None:
        self.now = 100.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def pacer(clock: Clock, seed: int = 1, **delays: float) -> RetryPacer:
    values = {"base_delay": 1.0, "max_delay": 8.0, "max_retry_after": 20.0} | delays
    return RetryPacer(BackoffDelays(**values), np.random.default_rng(seed), clock.sleep, clock)


TRANSIENT = JudgeTransientError("lost")


def test_the_delay_is_full_jitter_below_a_ceiling_that_doubles_up_to_the_maximum() -> None:
    clock = Clock()
    paced = pacer(clock)
    ceilings = [1.0, 2.0, 4.0, 8.0, 8.0, 8.0]
    for failures, ceiling in enumerate(ceilings, start=1):
        draws = [paced.delay_after(failures, TRANSIENT) for _ in range(200)]
        assert all(0 <= draw <= ceiling for draw in draws)
        assert max(draws) > 0.8 * ceiling
        assert min(draws) < 0.2 * ceiling


def test_the_same_seed_gives_the_same_delays_and_another_seed_other_ones() -> None:
    clock = Clock()
    first = [pacer(clock, seed=7).delay_after(n, TRANSIENT) for n in (1, 2, 3)]
    again = [pacer(clock, seed=7).delay_after(n, TRANSIENT) for n in (1, 2, 3)]
    other = [pacer(clock, seed=8).delay_after(n, TRANSIENT) for n in (1, 2, 3)]
    assert first == again
    assert first != other


def test_a_retry_after_longer_than_the_jitter_is_obeyed_and_one_above_the_maximum_is_cut() -> None:
    clock = Clock()
    paced = pacer(clock)
    asked = JudgeTransientError("slow down", retry_after=12.0)
    assert paced.delay_after(1, asked) == 12.0
    too_long = JudgeTransientError("slow down", retry_after=500.0)
    assert paced.delay_after(1, too_long) == 20.0
    short = JudgeTransientError("slow down", retry_after=0.0)
    assert 0 <= paced.delay_after(1, short) <= 1.0


def test_a_zero_base_delay_never_waits() -> None:
    clock = Clock()
    paced = pacer(clock, base_delay=0.0, max_delay=0.0)
    assert [paced.delay_after(n, TRANSIENT) for n in (1, 2, 3)] == [0.0, 0.0, 0.0]


def test_a_huge_failure_count_does_not_overflow() -> None:
    clock = Clock()
    assert 0 <= pacer(clock).delay_after(5000, TRANSIENT) <= 8.0


def test_a_fixed_pacer_waits_the_same_every_time_and_ignores_retry_after() -> None:
    clock = Clock()
    paced = RetryPacer.fixed(2.5, clock.sleep)
    assert paced.delay_after(1, TRANSIENT) == 2.5
    assert paced.delay_after(4, JudgeTransientError("x", retry_after=60.0)) == 2.5
    paced.wait(2.5, threading.Event())
    paced.wait(None, threading.Event())
    assert clock.slept == [2.5]


def test_a_rate_limit_holds_back_every_attempt_until_its_wait_is_over() -> None:
    clock = Clock()
    paced = pacer(clock)
    limited = JudgeTransientError("429", rate_limited=True, retry_after=10.0)
    assert paced.delay_after(1, limited) == 10.0
    paced.wait(None, threading.Event())
    assert clock.slept == [10.0]
    paced.wait(None, threading.Event())
    assert clock.slept == [10.0]


def test_a_failure_that_is_not_a_rate_limit_holds_back_nobody_else() -> None:
    clock = Clock()
    paced = pacer(clock)
    paced.delay_after(3, JudgeTransientError("timeout", retry_after=10.0))
    paced.delay_after(1, JudgeResponseError("bad"))
    paced.wait(None, threading.Event())
    assert clock.slept == []


def test_a_retry_waits_for_the_longer_of_its_own_delay_and_the_shared_deadline() -> None:
    clock = Clock()
    paced = pacer(clock)
    paced.delay_after(1, JudgeTransientError("429", rate_limited=True, retry_after=10.0))
    paced.wait(2.0, threading.Event())
    assert clock.slept == [10.0]
    paced.wait(3.0, threading.Event())
    assert clock.slept == [10.0, 3.0]


def test_the_hosted_pacer_takes_its_delays_from_the_openrouter_settings() -> None:
    clock = Clock()
    settings = openrouter_settings(retry_delay=2.0, retry_max_delay=2.0, retry_after_max=5.0)
    paced = RetryPacer.hosted(settings, np.random.default_rng(0), clock.sleep, clock)
    assert 0 <= paced.delay_after(9, TRANSIENT) <= 2.0
    assert paced.delay_after(1, JudgeTransientError("x", retry_after=60.0)) == 5.0


def test_the_openrouter_settings_refuse_a_longest_delay_below_the_first() -> None:
    with pytest.raises(ValueError, match="retry_max_delay"):
        openrouter_settings(retry_delay=5.0, retry_max_delay=1.0)


def test_without_an_injected_sleep_a_wait_ends_when_its_event_is_set() -> None:
    clock = Clock()
    paced = RetryPacer(BackoffDelays(1.0, 8.0, 20.0), None, clock=clock)
    interrupt = threading.Event()
    interrupt.set()
    paced.wait(3600.0, interrupt)
