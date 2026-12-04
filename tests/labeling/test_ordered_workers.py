import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from typing import Any

import pytest

from banhammer.labeling import OrderedWorkers, ordered_workers


class Probe:
    """Counts the calls of a task function, the most at once, and which finished."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active = 0
        self.peak = 0
        self.started: list[int] = []
        self.finished: list[int] = []

    def run(self, number: int, seconds: float = 0.0) -> int:
        with self._lock:
            self._active += 1
            self.peak = max(self.peak, self._active)
            self.started.append(number)
        try:
            time.sleep(seconds)
        finally:
            with self._lock:
                self._active -= 1
                self.finished.append(number)
        return number * 10


def test_the_results_come_in_the_order_of_the_items_whatever_finishes_first() -> None:
    probe = Probe()
    numbers = list(range(8))
    results = list(
        OrderedWorkers(4).map(lambda number: probe.run(number, (8 - number) * 0.005), numbers)
    )
    assert results == [number * 10 for number in numbers]
    assert sorted(probe.finished) == numbers


def test_no_more_tasks_than_the_concurrency_run_at_once() -> None:
    probe = Probe()
    list(OrderedWorkers(3).map(lambda number: probe.run(number, 0.01), range(12)))
    assert probe.peak == 3


def test_one_worker_runs_the_tasks_one_at_a_time_in_order() -> None:
    probe = Probe()
    list(OrderedWorkers(1).map(lambda number: probe.run(number, 0.001), range(6)))
    assert probe.peak == 1
    assert probe.started == list(range(6))


def test_no_items_give_no_results() -> None:
    assert list(OrderedWorkers(2).map(lambda number: number, [])) == []


def test_a_failure_stops_new_tasks_lets_those_in_flight_finish_and_is_raised() -> None:
    probe = Probe()
    one_started = threading.Event()

    def task(number: int) -> int:
        if number == 0:
            one_started.wait(timeout=5)
            message = "stop"
            raise RuntimeError(message)
        one_started.set()
        return probe.run(number, 0.1)

    with pytest.raises(RuntimeError, match="stop"):
        list(OrderedWorkers(2).map(task, range(10)))
    assert probe.started == [1]
    assert probe.finished == [1]


def test_the_failure_raised_is_the_first_in_item_order_not_the_first_to_happen() -> None:
    def task(number: int) -> int:
        if number == 1:
            time.sleep(0.05)
            message = "item one"
            raise RuntimeError(message)
        if number == 2:
            message = "item two"
            raise ValueError(message)
        return number

    with pytest.raises(RuntimeError, match="item one"):
        list(OrderedWorkers(3).map(task, range(3)))


def test_the_results_before_a_failure_are_given_first() -> None:
    def task(number: int) -> int:
        if number == 3:
            message = "stop"
            raise RuntimeError(message)
        return number

    given: list[int] = []
    with pytest.raises(RuntimeError, match="stop"):
        given.extend(OrderedWorkers(1).map(task, range(6)))
    assert given == [0, 1, 2]


def test_closing_the_results_early_starts_nothing_new_and_waits_for_those_in_flight() -> None:
    probe = Probe()
    with closing(
        OrderedWorkers(2).map(lambda number: probe.run(number, 0.1), range(10))
    ) as results:
        assert next(results) == 0
    assert sorted(probe.started) == sorted(probe.finished)
    assert len(probe.started) < 10
    assert {0, 1} <= set(probe.finished)


class StagedExecutor(ThreadPoolExecutor):
    """An executor that holds back the first submitted task until the second has failed.

    It stands for a worker thread that took the first item but was not scheduled yet while the
    second item ran and failed.
    """

    gate = threading.Event()

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._submitted = 0

    def submit(self, function: Any, /, *args: Any, **kwargs: Any) -> Any:
        self._submitted += 1
        position = self._submitted
        gate = self.gate

        def staged(*inner: Any, **keywords: Any) -> Any:
            if position == 1:
                gate.wait(timeout=5)
            try:
                return function(*inner, **keywords)
            finally:
                if position == 2:
                    gate.set()

        return super().submit(staged, *args, **kwargs)


def test_an_item_that_starts_after_a_later_failure_does_not_hide_that_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(StagedExecutor, "gate", threading.Event())
    monkeypatch.setattr(ordered_workers, "ThreadPoolExecutor", StagedExecutor)

    def task(number: int) -> int:
        if number == 1:
            message = "the real failure"
            raise RuntimeError(message)
        return number

    with pytest.raises(RuntimeError, match="the real failure"):
        list(OrderedWorkers(2).map(task, range(4)))


def test_no_more_items_than_the_concurrency_start_ahead_of_the_consumer() -> None:
    concurrency = 3
    started: list[int] = []
    lock = threading.Lock()
    head_may_finish = threading.Event()

    def task(number: int) -> int:
        with lock:
            started.append(number)
        if number == 0:
            head_may_finish.wait(timeout=5)
        elif number <= concurrency:
            message = "fast failure"
            raise RuntimeError(message)
        return number

    results = OrderedWorkers(concurrency).map(task, range(50))
    quiet = threading.Timer(0.3, head_may_finish.set)
    quiet.start()
    with pytest.raises(RuntimeError, match="fast failure"):
        for consumed, _ in enumerate(results):
            assert len(started) <= consumed + 1 + concurrency
    quiet.join()
    assert max(started) <= concurrency


def test_the_items_in_flight_never_run_past_the_window_while_the_head_is_slow() -> None:
    concurrency = 4
    started: list[int] = []
    lock = threading.Lock()
    release = threading.Event()

    def task(number: int) -> int:
        with lock:
            started.append(number)
        if number == 0:
            release.wait(timeout=5)
        return number

    results = OrderedWorkers(concurrency).map(task, range(40))
    releaser = threading.Timer(0.3, release.set)
    releaser.start()
    first = next(results)
    assert first == 0
    assert len(started) <= 1 + concurrency
    assert list(results) == list(range(1, 40))
    releaser.join()


def test_the_failures_after_the_first_are_logged_by_class_and_count_without_messages(
    caplog: pytest.LogCaptureFixture,
) -> None:
    both_started = threading.Barrier(3)

    def task(number: int) -> int:
        both_started.wait(timeout=5)
        if number == 0:
            message = "secret message text"
            raise RuntimeError(message)
        if number == 1:
            message = "other secret text"
            raise ValueError(message)
        time.sleep(0.05)
        message = "more secret text"
        raise ValueError(message)

    caplog.set_level(logging.WARNING)
    with pytest.raises(RuntimeError):
        list(OrderedWorkers(3).map(task, range(3)))
    assert "2 other" in caplog.text
    assert "ValueError" in caplog.text
    assert "secret" not in caplog.text


class HeadSkippedExecutor(ThreadPoolExecutor):
    """An executor that holds the first task back until the fourth has failed.

    The first task then finds the run stopped and is skipped; the test sets `head_done` once it is.
    """

    gate = threading.Event()
    head_done = threading.Event()

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._submitted = 0

    def submit(self, function: Any, /, *args: Any, **kwargs: Any) -> Any:
        self._submitted += 1
        position = self._submitted
        gate, head_done = self.gate, self.head_done

        def staged(*inner: Any, **keywords: Any) -> Any:
            if position == 1:
                gate.wait(timeout=5)
            try:
                return function(*inner, **keywords)
            finally:
                if position == 4:
                    gate.set()
                if position == 1:
                    head_done.set()

        return super().submit(staged, *args, **kwargs)


def test_the_lowest_failure_surfaces_even_when_a_lower_one_fails_after_the_head_is_skipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(HeadSkippedExecutor, "gate", threading.Event())
    monkeypatch.setattr(HeadSkippedExecutor, "head_done", threading.Event())
    monkeypatch.setattr(ordered_workers, "ThreadPoolExecutor", HeadSkippedExecutor)

    def task(number: int) -> int:
        if number == 3:
            message = "the failure of item three"
            raise RuntimeError(message)
        if number == 2:
            HeadSkippedExecutor.head_done.wait(timeout=5)
            time.sleep(0.2)
            message = "the lower failure of item two"
            raise ValueError(message)
        return number

    with pytest.raises(ValueError, match="item two"):
        list(OrderedWorkers(4).map(task, range(4)))


def test_closing_the_results_logs_every_failure_by_class_and_count_without_messages(
    caplog: pytest.LogCaptureFixture,
) -> None:
    closed = threading.Event()

    def task(number: int) -> int:
        if number == 0:
            return number
        closed.wait(timeout=5)
        message = "secret message text"
        raise ValueError(message) if number == 1 else KeyError(message)

    caplog.set_level(logging.WARNING)
    results = OrderedWorkers(3).map(task, range(3))
    assert next(results) == 0
    closed.set()
    results.close()
    assert "2 items failed" in caplog.text
    assert "ValueError" in caplog.text
    assert "KeyError" in caplog.text
    assert "secret" not in caplog.text
