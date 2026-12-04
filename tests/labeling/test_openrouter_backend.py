import json
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import httpx2
import pytest
from pydantic import BaseModel

from banhammer.labeling import (
    Budget,
    BudgetExceededError,
    CachedCall,
    CallCache,
    CallOutcome,
    JudgeAttemptsExhaustedError,
    JudgeClient,
    JudgeRejectedError,
    JudgeReplyTruncatedError,
    JudgeResponseError,
    JudgeStopRunError,
    JudgeTransientError,
    JudgeUnavailableError,
    OpenRouterJudgeBackend,
    RetryPacer,
)
from banhammer.labeling.constants import OPENROUTER_API_KEY_VARIABLE
from judge_double import request_for
from openrouter_double import (
    HOSTED_MODEL,
    PROVIDER,
    REVISION,
    hosted_model,
    hosted_request,
    openrouter_settings,
)

KEY = "sk-or-v1-" + "k" * 40  # pragma: allowlist secret
MESSAGE_IN_BODY = "SECRET-MESSAGE-TEXT"
COST = 0.0021


def completion_body(
    content: str = '{"is_bot_command": true}',
    finish: str = "stop",
    cost: float | None = COST,
    entries: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    usage: dict[str, object] = {"prompt_tokens": 31, "completion_tokens": 7, "total_tokens": 38}
    if cost is not None:
        usage["cost"] = cost
    choice: dict[str, object] = {
        "index": 0,
        "message": {"role": "assistant", "content": content},
        "finish_reason": finish,
    }
    if entries is not None:
        choice["logprobs"] = {"content": entries}
    return {"id": "gen-1", "provider": "Parasail", "choices": [choice], "usage": usage}


class Server:
    def __init__(self, handler: Callable[[httpx2.Request], httpx2.Response]) -> None:
        self.requests: list[httpx2.Request] = []
        self._handler = handler

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self._handler(request)


def backend_for(
    handler: Callable[[httpx2.Request], httpx2.Response], api_key: str | None = KEY
) -> tuple[OpenRouterJudgeBackend, Server]:
    server = Server(handler)
    backend = OpenRouterJudgeBackend(
        openrouter_settings(), api_key, hosted_model(), httpx2.MockTransport(server)
    )
    return backend, server


def ok(_request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(200, json=completion_body())


def test_a_request_pins_one_provider_forbids_retention_and_turns_reasoning_off() -> None:
    backend, server = backend_for(ok)
    request = hosted_request("!play x", system="rules")
    backend.complete(request)
    (sent,) = server.requests
    assert str(sent.url) == "https://openrouter.ai/api/v1/chat/completions"
    assert sent.method == "POST"
    body = json.loads(sent.content)
    assert body["model"] == HOSTED_MODEL
    assert body["provider"] == {
        "order": [PROVIDER],
        "quantizations": ["fp8"],
        "allow_fallbacks": False,
        "require_parameters": True,
        "zdr": True,
        "data_collection": "deny",
    }
    assert body["reasoning"] == {"effort": "none"}
    assert body["messages"] == [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": request.user},
    ]
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "answer", "schema": request.response_schema, "strict": True},
    }
    assert "logprobs" not in body
    assert request.revision not in sent.content.decode()
    assert request.prompt_version not in sent.content.decode()


def test_logprobs_are_asked_for_when_the_request_wants_them() -> None:
    backend, server = backend_for(ok)
    with pytest.raises(JudgeResponseError):
        backend.complete(hosted_request().model_copy(update={"top_logprobs": 5}))
    body = json.loads(server.requests[0].content)
    assert (body["logprobs"], body["top_logprobs"]) == (True, 5)


def test_the_key_travels_in_the_authorization_header_only() -> None:
    backend, server = backend_for(ok)
    backend.complete(hosted_request())
    (sent,) = server.requests
    assert sent.headers["authorization"] == f"Bearer {KEY}"
    assert KEY not in sent.content.decode()
    assert KEY not in str(sent.url)


def test_the_cost_is_what_openrouter_reports_in_dollars() -> None:
    backend, _ = backend_for(ok)
    completion = backend.complete(hosted_request())
    assert completion.cost == COST
    assert (completion.prompt_tokens, completion.completion_tokens) == (31, 7)
    assert completion.content == '{"is_bot_command": true}'


@pytest.mark.parametrize("cost", [None, 0, 0.0])
def test_a_reply_without_a_cost_or_with_a_zero_cost_stops_the_run_recorded_at_the_most_a_call_costs(
    cost: float | None,
) -> None:
    body = completion_body(cost=cost, content=MESSAGE_IN_BODY)
    if cost is not None:
        body["usage"]["cost"] = cost  # type: ignore[index]
    backend, _ = backend_for(lambda _r: httpx2.Response(200, json=body))
    with pytest.raises(JudgeStopRunError, match="no cost, or a cost of zero") as error:
        backend.complete(hosted_request())
    assert error.value.cost == openrouter_settings().max_call_cost_usd
    assert MESSAGE_IN_BODY not in str(error.value)


def test_a_reply_that_costs_more_than_a_call_may_is_recorded_at_its_cost_and_stops_the_run() -> (
    None
):
    backend, _ = backend_for(priced(0.07))
    with pytest.raises(JudgeStopRunError, match=r"0\.07 USD, above the 0\.05") as error:
        backend.complete(hosted_request())
    assert error.value.cost == 0.07


def test_an_unusable_reply_above_the_cap_also_stops_the_run() -> None:
    body = completion_body(finish="length", cost=0.2)
    backend, _ = backend_for(lambda _r: httpx2.Response(200, json=body))
    with pytest.raises(JudgeStopRunError) as error:
        backend.complete(hosted_request())
    assert error.value.cost == 0.2


def test_an_unusable_reply_that_reports_a_zero_cost_is_charged_the_most_a_call_may_cost() -> None:
    body = completion_body(finish="length", cost=0)
    body["usage"]["cost"] = 0  # type: ignore[index]
    backend, _ = backend_for(lambda _r: httpx2.Response(200, json=body))
    with pytest.raises(JudgeReplyTruncatedError) as error:
        backend.complete(hosted_request())
    assert error.value.cost == openrouter_settings().max_call_cost_usd


@pytest.mark.parametrize("served", [None, "Other Provider"])
def test_a_reply_from_another_provider_than_the_pinned_one_stops_the_run_at_the_max_cost(
    served: str | None,
) -> None:
    body = completion_body()
    if served is None:
        del body["provider"]
    else:
        body["provider"] = served
    backend, _ = backend_for(lambda _r: httpx2.Response(200, json=body))
    with pytest.raises(JudgeStopRunError, match="not the pinned one") as error:
        backend.complete(hosted_request())
    assert error.value.cost == openrouter_settings().max_call_cost_usd


@pytest.mark.parametrize("status", [408, 429, 500, 502, 503])
def test_a_failed_call_may_have_been_billed_so_it_carries_the_most_a_call_may_cost(
    status: int,
) -> None:
    backend, _ = backend_for(lambda _r: httpx2.Response(status))
    with pytest.raises(JudgeTransientError) as error:
        backend.complete(hosted_request())
    assert error.value.cost == openrouter_settings().max_call_cost_usd


@pytest.mark.parametrize(
    ("status", "header", "limited", "seconds"),
    [
        (429, "7", True, 7.0),
        (429, "2.5", True, 2.5),
        (429, "Wed, 21 Oct 2026 07:28:00 GMT", True, None),
        (429, "-3", True, None),
        (429, "nan", True, None),
        (429, None, True, None),
        (503, "30", False, 30.0),
        (500, None, False, None),
    ],
)
def test_a_transient_failure_says_whether_it_was_a_rate_limit_and_what_retry_after_asked(
    status: int, header: str | None, limited: bool, seconds: float | None
) -> None:
    headers = {} if header is None else {"Retry-After": header}
    backend, _ = backend_for(lambda _r: httpx2.Response(status, headers=headers))
    with pytest.raises(JudgeTransientError) as error:
        backend.complete(hosted_request())
    assert (error.value.rate_limited, error.value.retry_after) == (limited, seconds)
    assert error.value.cost == openrouter_settings().max_call_cost_usd


def test_a_lost_connection_and_a_refused_input_carry_the_most_a_call_may_cost() -> None:
    def lost(_request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("t")

    for handler, expected in (
        (lost, JudgeTransientError),
        (lambda _r: httpx2.Response(422), JudgeRejectedError),
    ):
        backend, _ = backend_for(handler)
        with pytest.raises(expected) as error:
            backend.complete(hosted_request())
        assert error.value.cost == openrouter_settings().max_call_cost_usd


def test_a_request_for_another_model_is_refused_before_any_call() -> None:
    backend, server = backend_for(ok)
    with pytest.raises(JudgeUnavailableError, match="not for the configured model"):
        backend.complete(request_for("!x"))
    assert server.requests == []


def test_the_timeout_of_the_settings_bounds_the_request() -> None:
    backend, server = backend_for(ok)
    backend.complete(hosted_request())
    expected = {"connect": 5.0, "read": 5.0, "write": 5.0, "pool": 5.0}
    assert server.requests[0].extensions["timeout"] == expected


@pytest.mark.parametrize("status", [408, 429, 500, 502, 503])
def test_retryable_statuses_are_transient(status: int) -> None:
    backend, _ = backend_for(lambda _r: httpx2.Response(status, text=MESSAGE_IN_BODY))
    with pytest.raises(JudgeTransientError, match=str(status)) as error:
        backend.complete(hosted_request())
    assert MESSAGE_IN_BODY not in str(error.value)


@pytest.mark.parametrize("status", [400, 413, 422])
def test_a_refused_input_is_a_rejection(status: int) -> None:
    backend, _ = backend_for(lambda _r: httpx2.Response(status, text=MESSAGE_IN_BODY))
    with pytest.raises(JudgeRejectedError, match=str(status)) as error:
        backend.complete(hosted_request())
    assert MESSAGE_IN_BODY not in str(error.value)
    assert KEY not in str(error.value)


@pytest.mark.parametrize("status", [401, 402, 403, 404])
def test_a_refusal_of_the_call_itself_stops_the_run_and_names_the_variable(status: int) -> None:
    backend, _ = backend_for(lambda _r: httpx2.Response(status, text=MESSAGE_IN_BODY))
    with pytest.raises(JudgeUnavailableError, match=str(status)) as error:
        backend.complete(hosted_request())
    assert not isinstance(error.value, JudgeRejectedError)
    assert OPENROUTER_API_KEY_VARIABLE in str(error.value)
    assert MESSAGE_IN_BODY not in str(error.value)
    assert KEY not in str(error.value)


@pytest.mark.parametrize("failure", [httpx2.ReadTimeout("t"), httpx2.ConnectError("c")])
def test_transport_failures_are_transient(failure: httpx2.TransportError) -> None:
    def fail(_request: httpx2.Request) -> httpx2.Response:
        raise failure

    backend, _ = backend_for(fail)
    with pytest.raises(JudgeTransientError, match=type(failure).__name__):
        backend.complete(hosted_request())


def test_an_unusable_reply_is_charged_what_openrouter_reported_for_it() -> None:
    backend, _ = backend_for(lambda _r: httpx2.Response(200, json=completion_body(finish="length")))
    with pytest.raises(JudgeReplyTruncatedError) as error:
        backend.complete(hosted_request())
    assert error.value.cost == COST


def test_an_unreadable_reply_is_charged_the_most_one_call_may_cost() -> None:
    backend, _ = backend_for(lambda _r: httpx2.Response(200, text="not json"))
    with pytest.raises(JudgeResponseError) as error:
        backend.complete(hosted_request())
    assert error.value.cost == openrouter_settings().max_call_cost_usd


def logprob_entries(content: str) -> list[dict[str, object]]:
    return [
        {"token": content, "logprob": -0.1, "top_logprobs": [{"token": content, "logprob": -0.1}]}
    ]


def test_logprobs_come_back_with_the_answer() -> None:
    content = '{"verdict": "same"}'
    body = completion_body(content=content, entries=logprob_entries(content))
    backend, _ = backend_for(lambda _r: httpx2.Response(200, json=body))
    completion = backend.complete(hosted_request().model_copy(update={"top_logprobs": 5}))
    assert [token.token for token in completion.token_logprobs] == [content]


@pytest.mark.parametrize(
    "body",
    [
        completion_body(),
        completion_body(entries=[]),
        completion_body(entries=logprob_entries("something else")),
    ],
    ids=["no-logprobs", "empty-logprobs", "tokens-do-not-spell-the-answer"],
)
def test_missing_or_wrong_logprobs_are_a_response_error_that_cost_money(
    body: dict[str, object],
) -> None:
    backend, _ = backend_for(lambda _r: httpx2.Response(200, json=body))
    with pytest.raises(JudgeResponseError) as error:
        backend.complete(hosted_request().model_copy(update={"top_logprobs": 5}))
    assert error.value.cost == COST


def test_readiness_is_only_that_the_key_is_set_and_makes_no_request() -> None:
    backend, server = backend_for(ok)
    backend.ensure_ready()
    assert server.requests == []


def test_readiness_without_a_key_names_the_variable() -> None:
    backend, server = backend_for(ok, api_key=None)
    with pytest.raises(JudgeUnavailableError, match=OPENROUTER_API_KEY_VARIABLE):
        backend.ensure_ready()
    assert server.requests == []


class Answer(BaseModel):
    is_bot_command: bool


def priced(cost: float) -> Callable[[httpx2.Request], httpx2.Response]:
    return lambda _request: httpx2.Response(200, json=completion_body(cost=cost))


def client_for(
    cache: CallCache, backend: OpenRouterJudgeBackend, limit: float, max_call: float = 0.004
) -> JudgeClient:
    settings = openrouter_settings(max_cost_usd=limit, max_call_cost_usd=max_call)
    budget = Budget(limit, cache.total_cost(), settings.max_call_cost_usd)
    return JudgeClient(
        backend, cache, budget, settings, RetryPacer.fixed(0.0, lambda _seconds: None)
    )


def test_the_dollar_stop_triggers_before_the_call_that_would_cross_the_cap(tmp_path: Path) -> None:
    backend, server = backend_for(priced(0.003))
    with closing(CallCache(tmp_path / "calls.jsonl")) as cache:
        client = client_for(cache, backend, limit=0.01)
        client.ask(hosted_request("!a"), Answer)
        client.ask(hosted_request("!b"), Answer)
        with pytest.raises(BudgetExceededError):
            client.ask(hosted_request("!c"), Answer)
        assert len(server.requests) == 2
        assert client.usage.calls_this_run == pytest.approx(0.006)
        assert cache.total_cost() == pytest.approx(0.006)


def test_what_earlier_runs_spent_counts_against_the_cap(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    first, _ = backend_for(priced(0.003))
    with closing(CallCache(path)) as cache:
        client = client_for(cache, first, limit=0.01)
        client.ask(hosted_request("!a"), Answer)
        client.ask(hosted_request("!b"), Answer)
    second, server = backend_for(priced(0.003))
    with closing(CallCache(path)) as cache:
        resumed = client_for(cache, second, limit=0.01)
        with pytest.raises(BudgetExceededError):
            resumed.ask(hosted_request("!c"), Answer)
    assert server.requests == []


def test_a_reply_without_a_cost_is_recorded_in_the_ledger_and_then_stops_the_client(
    tmp_path: Path,
) -> None:
    backend, server = backend_for(lambda _r: httpx2.Response(200, json=completion_body(cost=None)))
    path = tmp_path / "calls.jsonl"
    with closing(CallCache(path)) as cache:
        client = client_for(cache, backend, limit=1.0, max_call=0.05)
        with pytest.raises(JudgeStopRunError):
            client.ask(hosted_request(), Answer)
        assert len(server.requests) == 1
        assert cache.total_cost() == pytest.approx(0.05)
    (stored,) = (CachedCall.model_validate_json(line) for line in path.read_text().splitlines())
    assert (stored.outcome, stored.content) == (CallOutcome.MALFORMED, "")


def test_a_reply_above_the_cap_of_a_call_is_recorded_at_its_cost_and_stops_the_client(
    tmp_path: Path,
) -> None:
    backend, server = backend_for(priced(0.07))
    with closing(CallCache(tmp_path / "calls.jsonl")) as cache:
        client = client_for(cache, backend, limit=1.0, max_call=0.05)
        with pytest.raises(JudgeStopRunError):
            client.ask(hosted_request(), Answer)
        assert len(server.requests) == 1
        assert cache.total_cost() == pytest.approx(0.07)


def test_every_failed_attempt_of_a_hosted_call_is_a_ledger_line_that_is_never_served(
    tmp_path: Path,
) -> None:
    backend, server = backend_for(lambda _r: httpx2.Response(503))
    path = tmp_path / "calls.jsonl"
    with closing(CallCache(path)) as cache:
        client = client_for(cache, backend, limit=1.0, max_call=0.05)
        with pytest.raises(JudgeAttemptsExhaustedError):
            client.ask(hosted_request(), Answer)
        assert len(server.requests) == 3
        assert cache.total_cost() == pytest.approx(3 * 0.05)
        assert cache.get(hosted_request().cache_key()) is None
    lines = [CachedCall.model_validate_json(line) for line in path.read_text().splitlines()]
    assert {line.outcome for line in lines} == {CallOutcome.UNKNOWN_COST}
    assert {line.content for line in lines} == {""}


def test_a_refused_input_of_a_hosted_call_is_charged_and_recorded_before_it_is_raised(
    tmp_path: Path,
) -> None:
    backend, server = backend_for(lambda _r: httpx2.Response(413))
    with closing(CallCache(tmp_path / "calls.jsonl")) as cache:
        client = client_for(cache, backend, limit=1.0, max_call=0.05)
        with pytest.raises(JudgeRejectedError):
            client.ask(hosted_request(), Answer)
        assert len(server.requests) == 1
        assert cache.total_cost() == pytest.approx(0.05)


def test_failed_calls_count_against_the_dollar_cap(tmp_path: Path) -> None:
    backend, server = backend_for(lambda _r: httpx2.Response(503))
    with closing(CallCache(tmp_path / "calls.jsonl")) as cache:
        client = client_for(cache, backend, limit=0.12, max_call=0.05)
        with pytest.raises(BudgetExceededError, match=r"USD|units"):
            client.ask(hosted_request(), Answer)
        assert len(server.requests) == 2


def test_an_exhausted_call_does_not_leak_the_key_into_its_message(tmp_path: Path) -> None:
    backend, _ = backend_for(lambda _r: httpx2.Response(503, text=KEY))
    with closing(CallCache(tmp_path / "calls.jsonl")) as cache:
        client = client_for(cache, backend, limit=1.0, max_call=0.05)
        with pytest.raises(JudgeAttemptsExhaustedError) as error:
            client.ask(hosted_request(), Answer)
    assert KEY not in str(error.value)


def test_the_call_cache_holds_the_hosted_identity_and_never_the_key(tmp_path: Path) -> None:
    backend, _ = backend_for(priced(0.003))
    path = tmp_path / "calls.jsonl"
    with closing(CallCache(path)) as cache:
        client_for(cache, backend, limit=1.0, max_call=0.05).ask(hosted_request("!a"), Answer)
    text = path.read_text(encoding="utf-8")
    (stored,) = (CachedCall.model_validate_json(line) for line in text.splitlines())
    assert (stored.model, stored.revision) == (HOSTED_MODEL, hosted_model().revision)
    assert stored.revision == REVISION
    assert KEY not in text


def test_an_unusable_reply_from_another_provider_stops_the_run_after_one_request_and_one_line(
    tmp_path: Path,
) -> None:
    body = completion_body(entries=None)
    body["provider"] = "Other Provider"
    backend, server = backend_for(lambda _r: httpx2.Response(200, json=body))
    path = tmp_path / "calls.jsonl"
    request = hosted_request().model_copy(update={"top_logprobs": 5})
    with closing(CallCache(path)) as cache:
        client = client_for(cache, backend, limit=1.0, max_call=0.05)
        with pytest.raises(JudgeStopRunError, match="not the pinned one"):
            client.ask(request, Answer)
        assert len(server.requests) == 1
        assert cache.total_cost() == pytest.approx(0.05)
    assert len(path.read_text().splitlines()) == 1


def test_an_unusable_reply_from_the_pinned_provider_keeps_its_own_failure_and_cost() -> None:
    body = completion_body(finish="length", cost=0.01)
    backend, _ = backend_for(lambda _r: httpx2.Response(200, json=body))
    with pytest.raises(JudgeReplyTruncatedError) as error:
        backend.complete(hosted_request())
    assert error.value.cost == 0.01


def test_a_decoding_error_is_a_transient_failure_with_the_class_name_only() -> None:
    def broken(_request: httpx2.Request) -> httpx2.Response:
        raise httpx2.DecodingError(f"bad bytes {MESSAGE_IN_BODY}")

    backend, _ = backend_for(broken)
    with pytest.raises(JudgeTransientError) as error:
        backend.complete(hosted_request())
    assert str(error.value) == "judge call failed: DecodingError"
    assert error.value.cost == openrouter_settings().max_call_cost_usd


def with_details(details: object, prompt_tokens: int = 31) -> dict[str, object]:
    body = completion_body()
    usage: dict[str, object] = body["usage"]  # type: ignore[assignment]
    usage["prompt_tokens"] = prompt_tokens
    if details != "absent":
        usage["prompt_tokens_details"] = details
    return body


@pytest.mark.parametrize(
    ("details", "expected"),
    [
        ({"cached_tokens": 24}, 24),
        ({"cached_tokens": 0}, 0),
        ({"cached_tokens": 31}, 31),
        ("absent", None),
        (None, None),
        ({}, None),
        ({"cached_tokens": None}, None),
        ({"cached_tokens": -3}, None),
        ({"cached_tokens": "many"}, None),
        ({"cached_tokens": True}, None),
        ({"cached_tokens": 32}, None),
        ("x", None),
        ([1], None),
        (5, None),
        (True, None),
    ],
)
def test_the_cached_token_figure_is_read_when_it_makes_sense_and_unknown_otherwise(
    details: object, expected: int | None
) -> None:
    body = with_details(details)
    backend, _ = backend_for(lambda _r: httpx2.Response(200, json=body))
    completion = backend.complete(hosted_request())
    assert completion.cached_prompt_tokens == expected
    assert completion.prompt_tokens == 31


def test_the_cached_figure_is_stored_in_the_ledger_line_only_when_known(tmp_path: Path) -> None:
    lines: list[dict[str, object]] = []
    for details in ({"cached_tokens": 12}, "absent"):
        body = with_details(details)
        backend, _ = backend_for(lambda _r, body=body: httpx2.Response(200, json=body))
        path = tmp_path / f"{len(lines)}.jsonl"
        with closing(CallCache(path)) as cache:
            client_for(cache, backend, limit=1.0).ask(hosted_request(), Answer)
        lines.append(json.loads(path.read_text()))
    assert lines[0]["cached_prompt_tokens"] == 12
    assert "cached_prompt_tokens" not in lines[1]


def test_an_answer_from_the_call_cache_carries_the_figure_of_the_paid_call(tmp_path: Path) -> None:
    body = with_details({"cached_tokens": 12})
    backend, server = backend_for(lambda _r: httpx2.Response(200, json=body))
    with closing(CallCache(tmp_path / "calls.jsonl")) as cache:
        client = client_for(cache, backend, limit=1.0)
        first = client.ask(hosted_request(), Answer)
        again = client.ask(hosted_request(), Answer)
    assert len(server.requests) == 1
    assert (first.from_cache, again.from_cache) == (False, True)
    assert (first.cached_prompt_tokens, again.cached_prompt_tokens) == (12, 12)
    assert (first.prompt_tokens, again.prompt_tokens) == (31, 31)


BOUND = 10_000_000


def raw_reply(prompt_tokens: str, completion_tokens: str = "7") -> bytes:
    text = json.dumps(completion_body(cost=0.002))
    usage = f'"prompt_tokens": {prompt_tokens}, "completion_tokens": {completion_tokens}'
    return text.replace('"prompt_tokens": 31, "completion_tokens": 7', usage).encode()


def test_a_token_count_at_the_bound_is_read() -> None:
    backend, _ = backend_for(lambda _r: httpx2.Response(200, content=raw_reply(str(BOUND))))
    assert backend.complete(hosted_request()).prompt_tokens == BOUND


@pytest.mark.parametrize(
    "counts",
    [
        (str(BOUND + 1), "7"),
        ("31", str(BOUND + 1)),
        ("9" * 5000, "7"),
        ("31", "9" * 5000),
        ("1e30", "7"),
    ],
    ids=["prompt-over", "completion-over", "huge-prompt", "huge-completion", "float-exponent"],
)
def test_a_reply_with_an_absurd_token_count_is_unusable_charged_and_stored(
    counts: tuple[str, str], tmp_path: Path
) -> None:
    backend, server = backend_for(lambda _r: httpx2.Response(200, content=raw_reply(*counts)))
    path = tmp_path / "calls.jsonl"
    with closing(CallCache(path)) as cache:
        client = client_for(cache, backend, limit=1.0, max_call=0.05)
        with pytest.raises(JudgeAttemptsExhaustedError):
            client.ask(hosted_request(), Answer)
        assert len(server.requests) == 3
        assert cache.total_cost() == pytest.approx(3 * 0.05)
    stored = [CachedCall.model_validate_json(line) for line in path.read_text().splitlines()]
    assert {(line.outcome, line.content, line.prompt_tokens) for line in stored} == {
        (CallOutcome.MALFORMED, "", 0)
    }
    assert len(stored) == 3
