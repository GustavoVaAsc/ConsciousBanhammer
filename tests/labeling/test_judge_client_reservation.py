import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from pydantic import BaseModel, ConfigDict

from banhammer.labeling import (
    Budget,
    BudgetExceededError,
    CachedCall,
    CallCache,
    CallCacheError,
    CallOutcome,
    JudgeClient,
    JudgeCompletion,
    JudgeRejectedError,
    JudgeRequest,
    JudgeStopRunError,
    JudgeTransientError,
    JudgeUnavailableError,
    RetryPacer,
)
from judge_double import request_for, verdict
from openrouter_double import openrouter_settings

CALL_COST = 0.05
WAIT = 5.0


class Answer(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    is_bot_command: bool


class GatedBackend:
    """A paid backend double whose calls wait at a gate, so a test sees which are in flight."""

    def __init__(self, behaviour: Callable[[int], None] | None = None) -> None:
        self.gate = threading.Event()
        self.started = 0
        self.completed = 0
        self.ready_checks = 0
        self.ready_barrier: threading.Barrier | None = None
        self._behaviour = behaviour
        self._lock = threading.Lock()
        self._ready: Callable[[], None] | None = None

    def fail_readiness(self, failure: Callable[[], None]) -> None:
        self._ready = failure

    def ensure_ready(self) -> None:
        self.ready_checks += 1
        if self.ready_barrier is not None:
            self.ready_barrier.wait(timeout=WAIT)
        if self._ready is not None:
            self._ready()

    def close(self) -> None:
        pass

    def complete(self, request: JudgeRequest) -> JudgeCompletion:
        with self._lock:
            self.started += 1
            number = self.started
        self.gate.wait(timeout=WAIT)
        if self._behaviour is not None:
            self._behaviour(number)
        with self._lock:
            self.completed += 1
        return JudgeCompletion(
            content=verdict(True),
            prompt_tokens=10,
            completion_tokens=2,
            cost=CALL_COST,
            seconds=0.01,
        )


def client_for(
    tmp_path: Path,
    backend: GatedBackend,
    limit: float,
    pacer: RetryPacer | None = None,
) -> tuple[JudgeClient, CallCache, Budget]:
    cache = CallCache(tmp_path / "ledger.jsonl")
    budget = Budget(limit, cache.total_cost(), CALL_COST, unit="USD")
    pacer = pacer or RetryPacer.fixed(0.0, lambda _seconds: None)
    return JudgeClient(backend, cache, budget, openrouter_settings(), pacer), cache, budget


class Askers:
    """Threads that each ask one request and note how it ended, with events to wait on."""

    def __init__(self, client: JudgeClient, count: int, prefix: str = "!m") -> None:
        self.refused: list[int] = []
        self.answered: list[int] = []
        self._lock = threading.Lock()
        self._threads = [
            threading.Thread(target=self._ask, args=(client, f"{prefix}{number}", number))
            for number in range(count)
        ]

    def start(self) -> None:
        for thread in self._threads:
            thread.start()

    def join(self) -> None:
        for thread in self._threads:
            thread.join(timeout=WAIT)

    def _ask(self, client: JudgeClient, text: str, number: int) -> None:
        try:
            client.ask(request_for(text), Answer)
        except BudgetExceededError:
            with self._lock:
                self.refused.append(number)
        else:
            with self._lock:
                self.answered.append(number)


def wait_until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + WAIT
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.001)
    assert condition()


def test_a_cap_that_allows_k_calls_lets_only_k_start_whatever_the_number_of_threads(
    tmp_path: Path,
) -> None:
    backend = GatedBackend()
    client, cache, budget = client_for(tmp_path, backend, limit=0.26)
    askers = Askers(client, 12)
    askers.start()
    wait_until(lambda: len(askers.refused) == 7)
    assert backend.started == 5
    assert budget.reserved == pytest.approx(5 * CALL_COST)
    backend.gate.set()
    askers.join()
    assert backend.started == backend.completed == 5
    assert len(askers.answered) == 5
    assert len(cache) == 5
    assert cache.total_cost() == pytest.approx(5 * CALL_COST)
    assert budget.reserved == 0
    assert budget.spent < budget.limit
    cache.close()


def test_a_cold_ledger_of_k_calls_is_never_passed_when_the_calls_overlap(tmp_path: Path) -> None:
    backend = GatedBackend()
    client, cache, budget = client_for(tmp_path, backend, limit=1.0)
    backend.gate.set()
    askers = Askers(client, 40)
    askers.start()
    askers.join()
    assert budget.spent < budget.limit
    assert cache.total_cost() == pytest.approx(budget.spent)
    assert len(cache) == backend.completed
    cache.close()


def test_the_reservation_is_released_and_the_cost_recorded_when_a_call_succeeds(
    tmp_path: Path,
) -> None:
    backend = GatedBackend()
    backend.gate.set()
    client, cache, budget = client_for(tmp_path, backend, limit=1.0)
    client.ask(request_for("!x"), Answer)
    assert budget.reserved == 0
    assert budget.spent == pytest.approx(CALL_COST)
    assert cache.total_cost() == pytest.approx(CALL_COST)
    cache.close()


def test_a_transient_failure_is_charged_the_most_a_call_may_cost_and_the_retry_reserves_again(
    tmp_path: Path,
) -> None:
    def fail_first(number: int) -> None:
        if number == 1:
            message = "connection reset"
            raise JudgeTransientError(message, cost=CALL_COST)

    backend = GatedBackend(fail_first)
    backend.gate.set()
    client, cache, budget = client_for(tmp_path, backend, limit=1.0)
    client.ask(request_for("!x"), Answer)
    assert budget.reserved == 0
    assert budget.spent == pytest.approx(2 * CALL_COST)
    outcomes = [call.outcome for call in ledger_lines(tmp_path)]
    assert outcomes == [CallOutcome.UNKNOWN_COST, CallOutcome.ANSWERED]
    assert client.usage.transient_failures == 1
    cache.close()


def test_a_rate_limited_call_is_still_charged_and_its_wait_is_outside_the_reservation(
    tmp_path: Path,
) -> None:
    def limited_first(number: int) -> None:
        if number == 1:
            message = "429"
            raise JudgeTransientError(message, cost=CALL_COST, rate_limited=True, retry_after=9.0)

    backend = GatedBackend(limited_first)
    backend.gate.set()
    held: list[float] = []
    waits: list[float] = []

    def sleep(seconds: float) -> None:
        waits.append(seconds)
        held.append(budget.reserved)

    pacer = RetryPacer.hosted(openrouter_settings(), _rng(), sleep, lambda: 0.0)
    client, cache, budget = client_for(tmp_path, backend, limit=1.0, pacer=pacer)
    client.ask(request_for("!x"), Answer)
    assert waits == [9.0]
    assert held == [0]
    assert budget.spent == pytest.approx(2 * CALL_COST)
    cache.close()


def test_a_429_on_one_request_holds_back_the_first_attempt_of_another(tmp_path: Path) -> None:
    def limited_first(number: int) -> None:
        if number == 1:
            message = "429"
            raise JudgeTransientError(message, cost=CALL_COST, rate_limited=True, retry_after=9.0)

    backend = GatedBackend(limited_first)
    backend.gate.set()
    waits: list[float] = []

    def sleep(seconds: float) -> None:
        waits.append(seconds)
        if len(waits) == 1:
            client.ask(request_for("!other"), Answer)

    pacer = RetryPacer.hosted(openrouter_settings(), _rng(), sleep, lambda: 0.0)
    client, cache, _ = client_for(tmp_path, backend, limit=1.0, pacer=pacer)
    client.ask(request_for("!x"), Answer)
    assert waits == [9.0, 9.0]
    cache.close()


def test_a_refused_input_is_charged_and_releases_its_reservation(tmp_path: Path) -> None:
    def refuse(_number: int) -> None:
        message = "refused"
        raise JudgeRejectedError(message, cost=CALL_COST)

    backend = GatedBackend(refuse)
    backend.gate.set()
    client, cache, budget = client_for(tmp_path, backend, limit=1.0)
    with pytest.raises(JudgeRejectedError):
        client.ask(request_for("!x"), Answer)
    assert budget.reserved == 0
    assert budget.spent == pytest.approx(CALL_COST)
    assert [call.outcome for call in ledger_lines(tmp_path)] == [CallOutcome.UNKNOWN_COST]
    cache.close()


def test_a_backend_that_raises_something_else_releases_its_reservation(tmp_path: Path) -> None:
    def explode(_number: int) -> None:
        raise JudgeUnavailableError("no credit")

    backend = GatedBackend(explode)
    backend.gate.set()
    client, cache, budget = client_for(tmp_path, backend, limit=1.0)
    with pytest.raises(JudgeUnavailableError):
        client.ask(request_for("!x"), Answer)
    assert (budget.reserved, budget.spent) == (0, 0)
    cache.close()


def test_a_backend_that_is_not_ready_releases_its_reservation(tmp_path: Path) -> None:
    backend = GatedBackend()

    def down() -> None:
        raise JudgeUnavailableError("no key")

    backend.fail_readiness(down)
    client, cache, budget = client_for(tmp_path, backend, limit=1.0)
    with pytest.raises(JudgeUnavailableError):
        client.ask(request_for("!x"), Answer)
    assert budget.reserved == 0
    assert backend.started == 0
    cache.close()


def test_a_call_served_by_the_ledger_reserves_nothing_and_sends_nothing(tmp_path: Path) -> None:
    backend = GatedBackend()
    backend.gate.set()
    client, cache, budget = client_for(tmp_path, backend, limit=0.06)
    client.ask(request_for("!x"), Answer)
    with pytest.raises(BudgetExceededError):
        client.ask(request_for("!other"), Answer)
    again = client.ask(request_for("!x"), Answer)
    assert again.from_cache
    assert backend.started == 1
    assert budget.reserved == 0
    cache.close()


def test_a_reply_that_stops_the_run_is_recorded_and_no_attempt_starts_after_it(
    tmp_path: Path,
) -> None:
    def over_the_cap(_number: int) -> None:
        message = "a call cost more than the most one call may cost"
        raise JudgeStopRunError(message, cost=0.6)

    backend = GatedBackend(over_the_cap)
    backend.gate.set()
    client, cache, budget = client_for(tmp_path, backend, limit=5.0)
    with pytest.raises(JudgeStopRunError) as first:
        client.ask(request_for("!x"), Answer)
    with pytest.raises(JudgeStopRunError) as later:
        client.ask(request_for("!y"), Answer)
    assert later.value is first.value
    assert backend.started == 1
    assert budget.halted
    assert budget.spent == pytest.approx(0.6)
    assert [call.cost for call in ledger_lines(tmp_path)] == [0.6]
    cache.close()


def test_two_askers_of_the_same_request_make_one_call_and_the_second_reads_the_cache(
    tmp_path: Path,
) -> None:
    backend = GatedBackend()
    client, cache, _ = client_for(tmp_path, backend, limit=1.0)
    answers: list[bool] = []
    lock = threading.Lock()

    def ask() -> None:
        answer = client.ask(request_for("!same"), Answer)
        with lock:
            answers.append(answer.from_cache)

    threads = [threading.Thread(target=ask) for _ in range(2)]
    threads[0].start()
    wait_until(lambda: backend.started == 1)
    threads[1].start()
    backend.gate.set()
    for thread in threads:
        thread.join(timeout=WAIT)
    assert sorted(answers) == [False, True]
    assert backend.started == 1
    assert len(cache) == 1
    cache.close()


def test_two_clients_sharing_one_cache_and_one_budget_keep_one_whole_line_per_call(
    tmp_path: Path,
) -> None:
    cache = CallCache(tmp_path / "ledger.jsonl")
    budget = Budget(1.0, 0.0, CALL_COST, unit="USD")
    backends = [GatedBackend(), GatedBackend()]
    for backend in backends:
        backend.gate.set()
    clients = [
        JudgeClient(
            backend, cache, budget, openrouter_settings(), RetryPacer.fixed(0.0, lambda _s: None)
        )
        for backend in backends
    ]
    askers = [
        Askers(clients[0], 30, prefix="!lead"),
        Askers(clients[1], 30, prefix="!second"),
    ]
    for group in askers:
        group.start()
    for group in askers:
        group.join()
    cache.close()
    lines = ledger_lines(tmp_path)
    assert len(lines) == backends[0].completed + backends[1].completed
    assert len({call.key for call in lines}) == len(lines)
    assert sum(call.cost for call in lines) == pytest.approx(budget.spent)
    assert budget.spent < budget.limit
    assert budget.reserved == 0


def test_the_readiness_check_does_not_hold_the_client_lock(tmp_path: Path) -> None:
    backend = GatedBackend()
    backend.gate.set()
    backend.ready_barrier = threading.Barrier(2)
    client, cache, _ = client_for(tmp_path, backend, limit=1.0)
    askers = Askers(client, 2)
    askers.start()
    askers.join()
    assert len(askers.answered) == 2
    assert backend.ready_checks == 2
    cache.close()


def _rng() -> np.random.Generator:
    return np.random.default_rng(0)


def test_a_thread_waiting_on_a_long_retry_wakes_when_the_budget_is_halted(tmp_path: Path) -> None:
    def retry_much_later(number: int) -> None:
        if number == 1:
            message = "429"
            raise JudgeTransientError(message, cost=CALL_COST, rate_limited=True, retry_after=100.0)

    backend = GatedBackend(retry_much_later)
    backend.gate.set()
    settings = openrouter_settings(retry_after_max=120.0)
    pacer = RetryPacer.hosted(settings, _rng())
    client, cache, budget = client_for(tmp_path, backend, limit=1.0, pacer=pacer)
    reason = JudgeStopRunError("another call stopped the run", cost=0.06)
    outcome: list[BaseException] = []

    def ask() -> None:
        try:
            client.ask(request_for("!x"), Answer)
        except JudgeStopRunError as failure:
            outcome.append(failure)

    asker = threading.Thread(target=ask, daemon=True)
    started = time.monotonic()
    asker.start()
    wait_until(lambda: backend.started == 1)
    budget.halt(reason)
    asker.join(timeout=WAIT)
    assert not asker.is_alive()
    assert time.monotonic() - started < 30
    assert outcome == [reason]
    assert backend.started == 1
    cache.close()


def test_a_cache_that_cannot_write_halts_the_budget_and_stops_every_later_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = GatedBackend()
    backend.gate.set()
    client, cache, budget = client_for(tmp_path, backend, limit=1.0)

    def refuse(_self: CallCache, _call: CachedCall) -> None:
        message = "the ledger cannot be written"
        raise CallCacheError(message)

    monkeypatch.setattr(CallCache, "put", refuse)
    with pytest.raises(CallCacheError) as first:
        client.ask(request_for("!x"), Answer)
    assert budget.halted
    with pytest.raises(CallCacheError) as later:
        client.ask(request_for("!y"), Answer)
    assert later.value is first.value
    assert backend.started == 1
    cache.close()


def test_when_the_first_asker_gets_no_answer_the_waiting_ones_make_one_more_call_between_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse_the_first(number: int) -> None:
        if number == 1:
            message = "refused"
            raise JudgeRejectedError(message)

    backend = GatedBackend(refuse_the_first)
    client, cache, _ = client_for(tmp_path, backend, limit=1.0)
    joins = 0
    count = threading.Lock()
    real_join = JudgeClient._join_flight

    def counted(self: JudgeClient, key: str) -> threading.Event | None:
        nonlocal joins
        flight = real_join(self, key)
        with count:
            joins += 1
        return flight

    monkeypatch.setattr(JudgeClient, "_join_flight", counted)
    answers: list[bool] = []
    failures: list[BaseException] = []

    def ask() -> None:
        try:
            answers.append(client.ask(request_for("!same"), Answer).from_cache)
        except JudgeRejectedError as failure:
            failures.append(failure)

    threads = [threading.Thread(target=ask) for _ in range(3)]
    threads[0].start()
    wait_until(lambda: backend.started == 1)
    threads[1].start()
    threads[2].start()
    wait_until(lambda: joins == 3)
    backend.gate.set()
    for thread in threads:
        thread.join(timeout=WAIT)
    assert len(failures) == 1
    assert sorted(answers) == [False, True]
    assert backend.started == 2
    assert len(cache) == 1
    cache.close()


def ledger_lines(tmp_path: Path) -> list[CachedCall]:
    return [
        CachedCall.model_validate_json(line)
        for line in (tmp_path / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
    ]
