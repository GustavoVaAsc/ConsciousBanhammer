import threading
import time
from pathlib import Path

import pytest

from banhammer.labeling import (
    AnswerSource,
    Budget,
    BudgetExceededError,
    CallCache,
    JudgeClient,
    JudgeCompletion,
    JudgeRejectedError,
    JudgeRequest,
    JudgeTransientError,
    JudgeUnavailableError,
    ShuffleSeeder,
    TwoStepJudge,
    VerdictItem,
)
from judge_double import MODEL, REVISION, FakeJudgeBackend, labeling_settings
from stage1_double import (
    ALPHA_IDS,
    PROMPT_VERSION,
    is_hit_request,
    rule_of,
    stage1_prompt,
    two_step_backend,
    verdict_answer,
)

RULES = len(ALPHA_IDS)
CITED = verdict_answer("V1", 1, ["alpha-01"])
ITEMS = [
    VerdictItem(pair_id=f"alpha|m{n}", ruleset_id="alpha", parent=None, message=f"<t{n}>")
    for n in range(6)
]


class ProbedBackend:
    """Wraps a fake backend and records how many calls are in flight at once."""

    def __init__(
        self, inner: FakeJudgeBackend, *, barrier: threading.Barrier | None = None, delay: float = 0
    ) -> None:
        self._inner = inner
        self._barrier = barrier
        self._delay = delay
        self._lock = threading.Lock()
        self._active = 0
        self.peak = 0
        self.calls = 0
        self.failed_once: set[str] = set()
        self.transient_for: str | None = None
        self.raises: dict[str, Exception] = {}
        self.delays: dict[str, float] = {}

    @property
    def readiness_checks(self) -> int:
        return self._inner.readiness_checks

    def ensure_ready(self) -> None:
        self._inner.ensure_ready()

    def close(self) -> None:
        self._inner.close()

    def complete(self, request: JudgeRequest) -> JudgeCompletion:
        with self._lock:
            self._active += 1
            self.peak = max(self.peak, self._active)
            self.calls += 1
        try:
            if self._barrier is not None and is_hit_request(request):
                self._barrier.wait(timeout=5)
            time.sleep(self._delay)
            if is_hit_request(request):
                time.sleep(self.delays.get(rule_of(request), 0))
                if rule_of(request) in self.raises:
                    raise self.raises[rule_of(request)]
            self._fail_once(request)
            return self._inner.complete(request)
        finally:
            with self._lock:
                self._active -= 1

    def _fail_once(self, request: JudgeRequest) -> None:
        with self._lock:
            first = (
                self.transient_for is not None
                and is_hit_request(request)
                and rule_of(request) == self.transient_for
                and request.cache_key() not in self.failed_once
            )
            if first:
                self.failed_once.add(request.cache_key())
        if first:
            message = "connection reset"
            raise JudgeTransientError(message)


def judge_for(
    tmp_path: Path, backend: ProbedBackend, concurrency: int
) -> tuple[TwoStepJudge, CallCache, JudgeClient]:
    settings = labeling_settings(tmp_path, max_calls=1000)
    cache = CallCache(settings.cache_dir / "calls.jsonl")
    budget = Budget(1000, cache.cost_of(MODEL, REVISION, PROMPT_VERSION))
    client = JudgeClient(backend, cache, budget, settings)
    judge = TwoStepJudge(client, stage1_prompt(), ShuffleSeeder(5), 0.5, concurrency)
    return judge, cache, client


def backend_of(p_yes: float = 0.9) -> FakeJudgeBackend:
    return two_step_backend(
        lambda _target, rule: p_yes if rule == "alpha-01" else 0.1, default=CITED
    )


def test_the_calls_of_one_pair_are_in_flight_together_up_to_the_number_of_threads(
    tmp_path: Path,
) -> None:
    probe = ProbedBackend(backend_of(), barrier=threading.Barrier(RULES))
    judge, cache, _ = judge_for(tmp_path, probe, concurrency=8)
    outcome = judge.judge(ITEMS[0])
    cache.close()
    assert probe.peak == RULES
    assert probe.calls == RULES + 1
    assert outcome.answer is not None
    assert [hit.rule_id for hit in outcome.hits or ()] == ["alpha-01"]


def test_one_thread_asks_one_call_at_a_time(tmp_path: Path) -> None:
    probe = ProbedBackend(backend_of(), delay=0.01)
    judge, cache, _ = judge_for(tmp_path, probe, concurrency=1)
    judge.judge(ITEMS[0])
    cache.close()
    assert probe.peak == 1


def test_the_number_of_threads_is_the_most_in_flight(tmp_path: Path) -> None:
    probe = ProbedBackend(backend_of(), delay=0.05)
    judge, cache, _ = judge_for(tmp_path, probe, concurrency=2)
    judge.judge(ITEMS[0])
    cache.close()
    assert probe.peak == 2


def test_the_outcome_does_not_depend_on_the_number_of_threads(tmp_path: Path) -> None:
    outcomes = []
    for threads in (1, 8):
        directory = tmp_path / f"threads-{threads}"
        directory.mkdir()
        judge, cache, _ = judge_for(directory, ProbedBackend(backend_of(0.7)), threads)
        outcomes.append([judge.judge(item).model_dump() for item in ITEMS])
        cache.close()
    assert outcomes[0] == outcomes[1]


def test_the_cache_and_the_budget_count_every_call_once_under_concurrency(tmp_path: Path) -> None:
    probe = ProbedBackend(backend_of(), delay=0.005)
    judge, cache, client = judge_for(tmp_path, probe, concurrency=8)
    for item in ITEMS:
        judge.judge(item)
    cache.close()
    assert probe.calls == len(ITEMS) * (RULES + 1)
    assert client.usage.calls_this_run == probe.calls
    reopened = CallCache(tmp_path / "cache" / "calls.jsonl")
    assert len(reopened) == probe.calls
    reopened.close()


def test_a_second_pass_under_concurrency_is_served_by_the_cache(tmp_path: Path) -> None:
    first = ProbedBackend(backend_of())
    judge, cache, _ = judge_for(tmp_path, first, concurrency=8)
    for item in ITEMS:
        judge.judge(item)
    cache.close()
    second = ProbedBackend(backend_of(0.0))
    again, cache, _ = judge_for(tmp_path, second, concurrency=8)
    outcomes = [again.judge(item) for item in ITEMS]
    cache.close()
    assert second.calls == 0
    assert {outcome.source.value for outcome in outcomes} == {"cache"}


def test_the_retry_of_a_transient_failure_still_applies_to_a_call_in_a_thread(
    tmp_path: Path,
) -> None:
    probe = ProbedBackend(backend_of())
    probe.transient_for = "alpha-02"
    judge, cache, client = judge_for(tmp_path, probe, concurrency=8)
    outcome = judge.judge(ITEMS[0])
    cache.close()
    assert outcome.answer is not None
    assert client.usage.transient_failures == 1
    assert probe.calls == RULES + 1 + 1


@pytest.mark.parametrize("threads", [1, 8])
def test_a_budget_stop_is_raised_from_the_pair_whatever_the_threads(
    tmp_path: Path, threads: int
) -> None:
    settings = labeling_settings(tmp_path, max_calls=1)
    cache = CallCache(settings.cache_dir / "calls.jsonl")
    client = JudgeClient(ProbedBackend(backend_of()), cache, Budget(1), settings)
    judge = TwoStepJudge(client, stage1_prompt(), ShuffleSeeder(5), 0.5, threads)
    with pytest.raises(BudgetExceededError):
        for item in ITEMS:
            judge.judge(item)
    cache.close()
    assert 1 <= len(cache) <= threads


def test_a_failed_call_stops_the_calls_of_the_pair_that_have_not_started(tmp_path: Path) -> None:
    probe = ProbedBackend(backend_of(), barrier=threading.Barrier(2))
    probe.raises = {"alpha-01": JudgeRejectedError("refused")}
    probe.delays = {"alpha-02": 0.3}
    judge, cache, _ = judge_for(tmp_path, probe, concurrency=2)
    outcome = judge.judge(ITEMS[0])
    cache.close()
    assert outcome.source is AnswerSource.REJECTED
    assert probe.calls == 2


def test_one_thread_makes_no_call_after_the_first_failure(tmp_path: Path) -> None:
    probe = ProbedBackend(backend_of())
    probe.raises = {"alpha-01": JudgeRejectedError("refused")}
    judge, cache, _ = judge_for(tmp_path, probe, concurrency=1)
    judge.judge(ITEMS[0])
    cache.close()
    assert probe.calls == 1


def test_the_readiness_of_the_judge_is_checked_once_whatever_the_threads(tmp_path: Path) -> None:
    probe = ProbedBackend(backend_of(), barrier=threading.Barrier(RULES))
    judge, cache, _ = judge_for(tmp_path, probe, concurrency=8)
    for item in ITEMS:
        judge.judge(item)
    cache.close()
    assert probe.readiness_checks == 1


def test_a_stopping_error_wins_over_a_refusal_that_comes_first_in_rule_order(
    tmp_path: Path,
) -> None:
    probe = ProbedBackend(backend_of(), barrier=threading.Barrier(RULES))
    probe.raises = {
        "alpha-01": JudgeRejectedError("refused"),
        "alpha-03": JudgeUnavailableError("judge gone"),
    }
    judge, cache, _ = judge_for(tmp_path, probe, concurrency=8)
    with pytest.raises(JudgeUnavailableError):
        judge.judge(ITEMS[0])
    cache.close()


def test_a_budget_stop_wins_over_an_earlier_refusal_of_the_same_pair(tmp_path: Path) -> None:
    probe = ProbedBackend(backend_of(), barrier=threading.Barrier(RULES))
    probe.raises = {
        "alpha-01": JudgeRejectedError("refused"),
        "alpha-02": BudgetExceededError("spent"),
    }
    judge, cache, _ = judge_for(tmp_path, probe, concurrency=8)
    with pytest.raises(BudgetExceededError):
        judge.judge(ITEMS[0])
    cache.close()


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        (JudgeRejectedError("refused"), JudgeTransientError("reset"), AnswerSource.REJECTED),
        (JudgeTransientError("reset"), JudgeRejectedError("refused"), AnswerSource.EXHAUSTED),
    ],
    ids=["refused_first", "exhausted_first"],
)
def test_of_two_failures_that_only_leave_the_pair_unanswered_the_first_in_rule_order_decides(
    tmp_path: Path, first: Exception, second: Exception, expected: AnswerSource
) -> None:
    probe = ProbedBackend(backend_of())
    probe.raises = {"alpha-01": first, "alpha-02": second}
    probe.delays = {"alpha-01": 0.2}
    judge, cache, _ = judge_for(tmp_path, probe, concurrency=8)
    outcome = judge.judge(ITEMS[0])
    cache.close()
    assert outcome.source is expected
