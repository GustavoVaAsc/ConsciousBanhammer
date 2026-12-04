import json
import logging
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
    JudgeAttemptsExhaustedError,
    JudgeClient,
    JudgeRejectedError,
    JudgeReplyTruncatedError,
    JudgeRequest,
    JudgeResponseError,
    JudgeTransientError,
    JudgeTruncatedError,
    JudgeUnavailableError,
    LabelingSettings,
    RetryPacer,
)
from judge_double import (
    MODEL,
    PROMPT_VERSION,
    REVISION,
    FakeJudgeBackend,
    generated_token,
    labeling_settings,
    request_for,
    verdict,
)
from openrouter_double import openrouter_settings


class Answer(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    is_bot_command: bool


def client_for(
    tmp_path: Path,
    respond: Callable[[JudgeRequest], str],
    settings: LabelingSettings | None = None,
    ready: Callable[[], None] | None = None,
    limit: float = 100,
) -> tuple[JudgeClient, FakeJudgeBackend, CallCache, Budget, list[float]]:
    backend = FakeJudgeBackend(respond, ready)
    cache = CallCache(tmp_path / "calls.jsonl")
    budget = Budget(limit, cache.cost_of(MODEL, REVISION, PROMPT_VERSION))
    sleeps: list[float] = []
    active = settings or labeling_settings()
    client = JudgeClient(
        backend, cache, budget, active, RetryPacer.fixed(active.retry_delay, sleeps.append)
    )
    return client, backend, cache, budget, sleeps


def test_a_miss_calls_the_backend_stores_the_call_and_charges_the_budget(tmp_path: Path) -> None:
    client, backend, cache, budget, _ = client_for(tmp_path, lambda _r: verdict(True))
    request = request_for("!play x")
    answer = client.ask(request, Answer)
    assert answer.parsed == Answer(is_bot_command=True)
    assert not answer.from_cache
    assert backend.requests == [request]
    stored = cache.get(request.cache_key())
    assert stored is not None
    assert (stored.model, stored.revision, stored.prompt_version) == (
        request.model,
        request.revision,
        request.prompt_version,
    )
    assert stored.content == '{"is_bot_command":true}'
    assert budget.spent == 1.0


def test_a_hit_needs_neither_backend_nor_budget_nor_readiness(tmp_path: Path) -> None:
    client, backend, _, budget, _ = client_for(tmp_path, lambda _r: verdict(False), limit=1)
    client.ask(request_for("hola"), Answer)
    again = client.ask(request_for("hola"), Answer)
    assert again.from_cache
    assert again.parsed == Answer(is_bot_command=False)
    assert len(backend.requests) == 1
    assert backend.readiness_checks == 1
    assert budget.spent == 1.0


def test_a_warm_cache_works_when_the_judge_is_unavailable(tmp_path: Path) -> None:
    first, _, first_cache, *_ = client_for(tmp_path, lambda _r: verdict(True))
    first.ask(request_for("!x"), Answer)
    first_cache.close()

    def down() -> None:
        raise JudgeUnavailableError("down")

    second, backend, *_ = client_for(tmp_path, lambda _r: verdict(False), ready=down)
    assert second.ask(request_for("!x"), Answer).from_cache
    assert backend.requests == []
    assert backend.readiness_checks == 0


def test_readiness_is_checked_once_before_the_first_call_and_fails_fast(tmp_path: Path) -> None:
    def down() -> None:
        raise JudgeUnavailableError("down")

    client, backend, cache, *_ = client_for(tmp_path, lambda _r: verdict(True), ready=down)
    with pytest.raises(JudgeUnavailableError):
        client.ask(request_for("!x"), Answer)
    assert backend.requests == []
    assert len(cache) == 0
    cache.close()
    ready, backend, *_ = client_for(tmp_path, lambda _r: verdict(True))
    ready.ask(request_for("!x"), Answer)
    ready.ask(request_for("!y"), Answer)
    assert backend.readiness_checks == 1


def test_the_budget_stops_the_next_call_and_keeps_what_was_paid_for(tmp_path: Path) -> None:
    client, backend, cache, budget, _ = client_for(tmp_path, lambda _r: verdict(True), limit=2)
    client.ask(request_for("a"), Answer)
    client.ask(request_for("b"), Answer)
    with pytest.raises(BudgetExceededError):
        client.ask(request_for("c"), Answer)
    assert len(backend.requests) == 2
    assert len(cache) == 2
    assert budget.spent == 2.0


def test_a_budget_started_from_the_cache_counts_the_calls_of_earlier_runs(tmp_path: Path) -> None:
    first, _, first_cache, *_ = client_for(tmp_path, lambda _r: verdict(True), limit=2)
    first.ask(request_for("a"), Answer)
    first.ask(request_for("b"), Answer)
    first_cache.close()
    second, backend, *_ = client_for(tmp_path, lambda _r: verdict(True), limit=2)
    assert second.ask(request_for("a"), Answer).from_cache
    with pytest.raises(BudgetExceededError):
        second.ask(request_for("c"), Answer)
    assert backend.requests == []


def test_a_transient_failure_is_retried_after_the_delay(tmp_path: Path) -> None:
    calls = {"count": 0}

    def flaky(_request: JudgeRequest) -> str:
        calls["count"] += 1
        if calls["count"] < 3:
            raise JudgeTransientError("503")
        return verdict(True)

    settings = labeling_settings(max_attempts=3, retry_delay=0.5)
    client, backend, _, budget, sleeps = client_for(tmp_path, flaky, settings)
    assert client.ask(request_for("!x"), Answer).parsed.is_bot_command
    assert len(backend.requests) == 3
    assert sleeps == [0.5, 0.5]
    assert budget.spent == 1.0


def test_attempts_are_bounded_and_the_error_names_the_last_failure(tmp_path: Path) -> None:
    def broken(_request: JudgeRequest) -> str:
        raise JudgeTransientError("503")

    client, backend, cache, _, _ = client_for(tmp_path, broken, labeling_settings(max_attempts=2))
    with pytest.raises(JudgeAttemptsExhaustedError, match=r"2 attempts.*JudgeTransientError"):
        client.ask(request_for("!x"), Answer)
    assert len(backend.requests) == 2
    assert len(cache) == 0


def test_a_rejection_is_not_retried(tmp_path: Path) -> None:
    def rejected(_request: JudgeRequest) -> str:
        raise JudgeRejectedError("401")

    client, backend, *_ = client_for(tmp_path, rejected)
    with pytest.raises(JudgeRejectedError):
        client.ask(request_for("!x"), Answer)
    assert len(backend.requests) == 1


@pytest.mark.parametrize(
    "content",
    ['{"is_bot_command": "yes"}', '{"is_bot_command": true, "note": "x"}', "I refuse", "{}"],
    ids=["wrong-type", "extra-field", "not-json", "missing-field"],
)
def test_an_answer_outside_the_schema_is_retried_then_refused_without_quoting_it(
    tmp_path: Path, content: str
) -> None:
    secret = f"{content} SECRET-MESSAGE-TEXT"
    client, backend, cache, budget, _ = client_for(
        tmp_path, lambda _r: secret, labeling_settings(max_attempts=2)
    )
    with pytest.raises(JudgeAttemptsExhaustedError) as error:
        client.ask(request_for("!x"), Answer)
    assert "SECRET" not in str(error.value)
    assert "SECRET" not in str(error.value.__cause__)
    assert len(backend.requests) == 2
    assert len(cache) == 0
    assert budget.spent == 2.0


@pytest.mark.parametrize(
    "content",
    [
        '{"is_bot_command": false, "is_bot_command": true}',
        '{"is_bot_command": true, "is_bot_command": true}',
    ],
    ids=["conflicting", "identical"],
)
def test_an_answer_that_repeats_a_key_is_retried_and_never_stored_as_answered(
    tmp_path: Path, content: str
) -> None:
    client, backend, cache, budget, _ = client_for(
        tmp_path, lambda _r: content, labeling_settings(max_attempts=2)
    )
    with pytest.raises(JudgeAttemptsExhaustedError):
        client.ask(request_for("!x"), Answer)
    assert len(backend.requests) == 2
    assert len(cache) == 0
    assert budget.spent == 2.0


def test_a_deeply_nested_answer_is_retried_and_never_stored_as_answered(tmp_path: Path) -> None:
    nested = "[" * 100_000 + "]" * 100_000
    client, backend, cache, budget, _ = client_for(
        tmp_path, lambda _r: nested, labeling_settings(max_attempts=2)
    )
    with pytest.raises(JudgeAttemptsExhaustedError):
        client.ask(request_for("!x"), Answer)
    assert len(backend.requests) == 2
    assert len(cache) == 0
    assert budget.spent == 2.0


def test_a_valid_answer_after_one_that_repeats_a_key_is_stored(tmp_path: Path) -> None:
    answers = iter(['{"is_bot_command": false, "is_bot_command": true}', verdict(False)])
    client, _, cache, _, _ = client_for(tmp_path, lambda _r: next(answers))
    assert client.ask(request_for("hola"), Answer).parsed == Answer(is_bot_command=False)
    assert len(cache) == 1


def test_a_valid_answer_after_an_invalid_one_is_stored(tmp_path: Path) -> None:
    answers = iter(["garbage", verdict(False)])
    client, _, cache, _, _ = client_for(tmp_path, lambda _r: next(answers))
    assert client.ask(request_for("hola"), Answer).parsed == Answer(is_bot_command=False)
    assert len(cache) == 1


def test_the_budget_is_checked_before_every_attempt(tmp_path: Path) -> None:
    def invalid(_request: JudgeRequest) -> str:
        return "garbage"

    client, backend, *_ = client_for(tmp_path, invalid, labeling_settings(max_attempts=5), limit=2)
    with pytest.raises(BudgetExceededError):
        client.ask(request_for("!x"), Answer)
    assert len(backend.requests) == 2


def test_a_cached_entry_that_no_longer_fits_the_schema_fails_loudly(tmp_path: Path) -> None:
    request = request_for("!x")
    cache = CallCache(tmp_path / "calls.jsonl")
    cache.put(
        CachedCall(
            content=json.dumps({"other": 1}),
            outcome=CallOutcome.ANSWERED,
            prompt_tokens=1,
            completion_tokens=1,
            cost=1.0,
            seconds=0.0,
            key=request.cache_key(),
            model=request.model,
            revision=request.revision,
            prompt_version=request.prompt_version,
        )
    )
    cache.close()
    client, backend, *_ = client_for(tmp_path, lambda _r: verdict(True))
    with pytest.raises(CallCacheError, match="prompt version"):
        client.ask(request, Answer)
    assert backend.requests == []


def test_a_truncated_reply_at_temperature_zero_is_not_repeated_and_its_cost_is_kept(
    tmp_path: Path,
) -> None:
    def always_cut_off(_request: JudgeRequest) -> str:
        raise JudgeReplyTruncatedError("judge reply stopped at the token limit", cost=1.0)

    client, backend, cache, budget, sleeps = client_for(tmp_path, always_cut_off)
    with pytest.raises(JudgeTruncatedError, match="token limit"):
        client.ask(request_for("!x"), Answer)
    assert len(backend.requests) == 1
    assert sleeps == []
    assert budget.spent == 1.0
    assert cache.cost_of(MODEL, REVISION, PROMPT_VERSION) == 1.0
    assert issubclass(JudgeTruncatedError, JudgeAttemptsExhaustedError)


def test_a_truncated_reply_at_a_positive_temperature_is_retried(tmp_path: Path) -> None:
    calls = {"count": 0}

    def cut_off_once(_request: JudgeRequest) -> str:
        calls["count"] += 1
        if calls["count"] == 1:
            raise JudgeReplyTruncatedError("judge reply stopped at the token limit", cost=1.0)
        return verdict(True)

    client, backend, _, budget, sleeps = client_for(tmp_path, cut_off_once)
    request = request_for("!x").model_copy(update={"temperature": 0.7})
    assert client.ask(request, Answer).parsed.is_bot_command
    assert len(backend.requests) == 2
    assert len(sleeps) == 1
    assert budget.spent == 2.0


def test_a_truncation_at_temperature_zero_is_logged_with_the_request_key_and_no_text(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    def always_cut_off(_request: JudgeRequest) -> str:
        raise JudgeReplyTruncatedError("judge reply stopped at the token limit", cost=1.0)

    client, _, _, _, _ = client_for(tmp_path, always_cut_off)
    request = request_for("!SECRET-TEXT")
    with (
        caplog.at_level(logging.WARNING, logger="banhammer.labeling.judge_client"),
        pytest.raises(JudgeTruncatedError),
    ):
        client.ask(request, Answer)
    assert request.cache_key()[:12] in caplog.text
    assert "SECRET-TEXT" not in caplog.text


def test_a_reply_that_is_not_a_completion_is_retried_and_its_cost_is_kept(
    tmp_path: Path,
) -> None:
    calls = {"count": 0}

    def once_malformed(_request: JudgeRequest) -> str:
        calls["count"] += 1
        if calls["count"] == 1:
            raise JudgeResponseError("judge reply holds no finished answer", cost=1.0)
        return verdict(True)

    client, backend, cache, budget, sleeps = client_for(tmp_path, once_malformed)
    assert client.ask(request_for("!x"), Answer).parsed.is_bot_command
    assert len(backend.requests) == 2
    assert len(sleeps) == 1
    assert len(cache) == 1
    assert budget.spent == 2.0
    assert cache.cost_of(MODEL, REVISION, PROMPT_VERSION) == 2.0
    lines = (tmp_path / "calls.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["outcome"] for line in lines] == ["malformed", "answered"]
    assert json.loads(lines[0])["content"] == ""


def test_a_reply_that_is_never_a_completion_exhausts_the_attempts(tmp_path: Path) -> None:
    def never(_request: JudgeRequest) -> str:
        raise JudgeResponseError("not a completion")

    client, backend, *_ = client_for(tmp_path, never, labeling_settings(max_attempts=2))
    with pytest.raises(JudgeAttemptsExhaustedError, match="JudgeResponseError"):
        client.ask(request_for("!x"), Answer)
    assert len(backend.requests) == 2


def test_a_paid_for_answer_outside_the_schema_stays_in_the_budget_after_a_restart(
    tmp_path: Path,
) -> None:
    client, _, cache, budget, _ = client_for(
        tmp_path, lambda _r: "garbage", labeling_settings(max_attempts=2)
    )
    with pytest.raises(JudgeAttemptsExhaustedError):
        client.ask(request_for("!x"), Answer)
    assert budget.spent == 2.0
    assert cache.get(request_for("!x").cache_key()) is None
    cache.close()
    assert CallCache(tmp_path / "calls.jsonl").cost_of(MODEL, REVISION, PROMPT_VERSION) == 2.0
    stored = (tmp_path / "calls.jsonl").read_text(encoding="utf-8")
    assert "garbage" not in stored


def test_a_refusal_is_free_not_stored_and_asked_again_next_time(tmp_path: Path) -> None:
    def refuse(_request: JudgeRequest) -> str:
        raise JudgeRejectedError("judge refused the input with status 400")

    client, backend, cache, budget, _ = client_for(tmp_path, refuse)
    request = request_for("a very long message")
    for _ in range(2):
        with pytest.raises(JudgeRejectedError):
            client.ask(request, Answer)
    assert len(backend.requests) == 2
    assert len(cache) == 0
    assert (tmp_path / "calls.jsonl").read_text(encoding="utf-8") == ""
    assert budget.spent == 0.0


def test_the_answer_is_stored_in_its_canonical_form_not_as_the_judge_wrote_it(
    tmp_path: Path,
) -> None:
    wordy = '{ "is_bot_command" :   true }'
    client, _, cache, _, _ = client_for(tmp_path, lambda _r: wordy)
    request = request_for("!x")
    client.ask(request, Answer)
    stored = cache.get(request.cache_key())
    assert stored is not None
    assert stored.content == '{"is_bot_command":true}'


def test_transient_failures_are_counted_without_a_charge(tmp_path: Path) -> None:
    calls = {"count": 0}

    def flaky(_request: JudgeRequest) -> str:
        calls["count"] += 1
        if calls["count"] <= 2:
            raise JudgeTransientError("503")
        return verdict(True)

    client, _, _, budget, _ = client_for(tmp_path, flaky)
    client.ask(request_for("!x"), Answer)
    assert client.usage.transient_failures == 2
    assert client.usage.calls_this_run == 1.0
    assert client.usage.cache_calls_total == 1.0
    assert budget.spent == 1.0


def test_exhausted_attempts_are_not_cached_so_a_rerun_tries_again(tmp_path: Path) -> None:
    def broken(_request: JudgeRequest) -> str:
        raise JudgeTransientError("503")

    client, _, cache, _, _ = client_for(tmp_path, broken, labeling_settings(max_attempts=1))
    with pytest.raises(JudgeAttemptsExhaustedError):
        client.ask(request_for("!x"), Answer)
    assert cache.get(request_for("!x").cache_key()) is None
    cache.close()
    retry, backend, *_ = client_for(tmp_path, lambda _r: verdict(True))
    assert not retry.ask(request_for("!x"), Answer).from_cache
    assert len(backend.requests) == 1


def test_after_exhausted_attempts_readiness_is_checked_again_so_a_dead_judge_stops_the_run(
    tmp_path: Path,
) -> None:
    state = {"checks": 0}

    def ready() -> None:
        state["checks"] += 1
        if state["checks"] > 1:
            raise JudgeUnavailableError("down")

    def broken(_request: JudgeRequest) -> str:
        raise JudgeTransientError("lost connection")

    client, backend, *_ = client_for(tmp_path, broken, labeling_settings(max_attempts=1), ready)
    with pytest.raises(JudgeAttemptsExhaustedError):
        client.ask(request_for("!a"), Answer)
    with pytest.raises(JudgeUnavailableError):
        client.ask(request_for("!b"), Answer)
    assert len(backend.requests) == 1


def test_the_budget_counts_only_the_current_model_commit_and_prompt_version(
    tmp_path: Path,
) -> None:
    other = request_for("!x").model_copy(update={"prompt_version": "older"})
    first, _, cache, *_ = client_for(tmp_path, lambda _r: verdict(True), limit=1)
    first.ask(other, Answer)
    assert cache.cost_of(MODEL, REVISION, PROMPT_VERSION) == 0.0
    cache.close()
    second, backend, *_ = client_for(tmp_path, lambda _r: verdict(True), limit=1)
    second.ask(request_for("!x"), Answer)
    assert len(backend.requests) == 1


def test_the_logprobs_of_an_answer_come_back_fresh_and_from_the_cache(tmp_path: Path) -> None:
    tokens = (generated_token("true", -0.2, (("true", -0.2), ("false", -1.8))),)
    backend = FakeJudgeBackend(lambda _r: verdict(True), tokens=lambda _r: tokens)
    cache = CallCache(tmp_path / "calls.jsonl")
    client = JudgeClient(backend, cache, Budget(10), labeling_settings())
    request = request_for("!x").model_copy(update={"top_logprobs": 5})
    fresh = client.ask(request, Answer)
    cache.close()
    reopened = JudgeClient(
        FakeJudgeBackend(lambda _r: verdict(True)),
        CallCache(tmp_path / "calls.jsonl"),
        Budget(10),
        labeling_settings(),
    )
    stored = reopened.ask(request, Answer)
    assert (fresh.from_cache, stored.from_cache) == (False, True)
    assert fresh.token_logprobs == stored.token_logprobs == tokens


def test_an_answer_that_asked_for_no_logprobs_has_none(tmp_path: Path) -> None:
    client, *_ = client_for(tmp_path, lambda _r: verdict(True))
    assert client.ask(request_for("!x"), Answer).token_logprobs == ()


def test_a_hosted_pacer_waits_a_seeded_jittered_backoff_between_attempts(tmp_path: Path) -> None:
    settings = openrouter_settings(retry_delay=1.0, retry_max_delay=4.0, max_attempts=3)
    sleeps: list[float] = []
    failures = [JudgeTransientError("lost"), JudgeTransientError("lost")]

    def respond(_request: JudgeRequest) -> str:
        if failures:
            raise failures.pop()
        return verdict(True)

    backend = FakeJudgeBackend(respond)
    cache = CallCache(tmp_path / "calls.jsonl")
    pacer = RetryPacer.hosted(settings, np.random.default_rng(3), sleeps.append)
    client = JudgeClient(backend, cache, Budget(100.0, 0.0, 0.05, unit="USD"), settings, pacer)
    client.ask(request_for("!x"), Answer)
    mirror = np.random.default_rng(3)
    assert sleeps == [mirror.uniform(0.0, 1.0), mirror.uniform(0.0, 2.0)]
    cache.close()
