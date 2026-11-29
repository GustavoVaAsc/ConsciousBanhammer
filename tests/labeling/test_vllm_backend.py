import json
from collections.abc import Callable

import httpx2
import pytest

from banhammer.labeling import (
    JudgeRejectedError,
    JudgeResponseError,
    JudgeTransientError,
    JudgeUnavailableError,
    VllmJudgeBackend,
)
from judge_double import MODEL, labeling_settings, request_for

KEY = "k" * 40  # pragma: allowlist secret
MESSAGE_IN_BODY = "SECRET-MESSAGE-TEXT"


def completion_body(
    content: str = '{"is_bot_command": true}', finish: str = "stop"
) -> dict[str, object]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish,
            }
        ],
        "usage": {"prompt_tokens": 31, "completion_tokens": 7, "total_tokens": 38},
    }


class Server:
    def __init__(self, handler: Callable[[httpx2.Request], httpx2.Response]) -> None:
        self.requests: list[httpx2.Request] = []
        self._handler = handler

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self._handler(request)


def backend_for(
    handler: Callable[[httpx2.Request], httpx2.Response], api_key: str | None = KEY
) -> tuple[VllmJudgeBackend, Server]:
    server = Server(handler)
    backend = VllmJudgeBackend(labeling_settings(), api_key, httpx2.MockTransport(server))
    return backend, server


def ok(_request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(200, json=completion_body())


def test_a_request_is_a_json_schema_chat_completion_with_the_bearer_key() -> None:
    backend, server = backend_for(ok)
    request = request_for("!play x", system="rules")
    completion = backend.complete(request)
    (sent,) = server.requests
    assert str(sent.url) == "http://127.0.0.1:8000/v1/chat/completions"
    assert sent.method == "POST"
    assert sent.headers["authorization"] == f"Bearer {KEY}"
    body = json.loads(sent.content)
    assert body["model"] == MODEL
    assert body["messages"] == [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": request.user},
    ]
    assert body["temperature"] == 0.0
    assert body["max_tokens"] == request.max_tokens
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "answer", "schema": request.response_schema, "strict": True},
    }
    assert request.revision not in sent.content.decode()
    assert request.prompt_version not in sent.content.decode()
    assert completion.content == '{"is_bot_command": true}'
    assert (completion.prompt_tokens, completion.completion_tokens) == (31, 7)
    assert completion.cost == 1.0
    assert completion.seconds >= 0


def test_the_timeout_of_the_settings_bounds_every_phase() -> None:
    backend, server = backend_for(ok)
    backend.complete(request_for("!x"))
    backend.ensure_ready()
    expected = {"connect": 5.0, "read": 5.0, "write": 5.0, "pool": 5.0}
    assert [sent.extensions["timeout"] for sent in server.requests] == [expected, expected]


@pytest.mark.parametrize("status", [408, 429, 500, 502, 503])
def test_retryable_statuses_are_transient(status: int) -> None:
    backend, _ = backend_for(lambda _r: httpx2.Response(status, text=MESSAGE_IN_BODY))
    with pytest.raises(JudgeTransientError, match=str(status)) as error:
        backend.complete(request_for("!x"))
    assert MESSAGE_IN_BODY not in str(error.value)


@pytest.mark.parametrize("status", [400, 413, 422])
def test_a_refused_input_is_a_rejection_that_never_quotes_the_body(status: int) -> None:
    backend, _ = backend_for(lambda _r: httpx2.Response(status, text=MESSAGE_IN_BODY))
    with pytest.raises(JudgeRejectedError, match=str(status)) as error:
        backend.complete(request_for("!x"))
    assert MESSAGE_IN_BODY not in str(error.value)
    assert KEY not in str(error.value)


@pytest.mark.parametrize("status", [401, 403, 404, 405])
def test_a_client_error_about_the_setup_stops_the_run_and_never_quotes_the_body(
    status: int,
) -> None:
    backend, _ = backend_for(lambda _r: httpx2.Response(status, text=MESSAGE_IN_BODY))
    with pytest.raises(JudgeUnavailableError, match=str(status)) as error:
        backend.complete(request_for("!x"))
    assert not isinstance(error.value, JudgeRejectedError)
    assert MESSAGE_IN_BODY not in str(error.value)
    assert KEY not in str(error.value)


def test_a_bad_key_names_the_variable() -> None:
    backend, _ = backend_for(lambda _r: httpx2.Response(401))
    with pytest.raises(JudgeUnavailableError, match="VLLM_API_KEY"):
        backend.complete(request_for("!x"))


@pytest.mark.parametrize("failure", [httpx2.ReadTimeout("t"), httpx2.ConnectError("c")])
def test_transport_failures_are_transient(failure: httpx2.TransportError) -> None:
    def fail(_request: httpx2.Request) -> httpx2.Response:
        raise failure

    backend, _ = backend_for(fail)
    with pytest.raises(JudgeTransientError, match=type(failure).__name__):
        backend.complete(request_for("!x"))


@pytest.mark.parametrize(
    "response",
    [
        httpx2.Response(200, text="not json"),
        httpx2.Response(200, json={"choices": []}),
        httpx2.Response(200, json={"choices": [{"message": {"content": None}}]}),
        httpx2.Response(200, json=completion_body(finish="length")),
        httpx2.Response(200, json={**completion_body(), "usage": {}}),
        httpx2.Response(
            200,
            json={**completion_body(), "usage": {"prompt_tokens": -1, "completion_tokens": 1}},
        ),
    ],
    ids=["not-json", "no-choices", "null-content", "truncated", "no-usage", "negative-usage"],
)
def test_a_reply_that_is_not_a_completion_is_a_response_error_that_still_cost_a_call(
    response: httpx2.Response,
) -> None:
    backend, _ = backend_for(lambda _r: response)
    with pytest.raises(JudgeResponseError) as error:
        backend.complete(request_for("!x"))
    assert error.value.cost == 1.0


def test_extra_fields_of_the_server_are_ignored() -> None:
    body = {**completion_body(), "system_fingerprint": "x", "prompt_logprobs": None}
    backend, _ = backend_for(lambda _r: httpx2.Response(200, json=body))
    assert backend.complete(request_for("!x")).content == '{"is_bot_command": true}'


def test_readiness_checks_health_without_the_chat_endpoint() -> None:
    backend, server = backend_for(lambda _r: httpx2.Response(200))
    backend.ensure_ready()
    (sent,) = server.requests
    assert (sent.method, str(sent.url)) == ("GET", "http://127.0.0.1:8000/health")


def test_readiness_without_a_key_fails_before_any_request() -> None:
    backend, server = backend_for(ok, api_key=None)
    with pytest.raises(JudgeUnavailableError, match="VLLM_API_KEY"):
        backend.ensure_ready()
    assert server.requests == []


def test_readiness_when_the_judge_is_down_says_how_to_start_it() -> None:
    def refuse(_request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused")

    backend, _ = backend_for(refuse)
    with pytest.raises(JudgeUnavailableError, match=r"docker compose --profile judge up") as error:
        backend.ensure_ready()
    assert "127.0.0.1:8000" in str(error.value)
    assert KEY not in str(error.value)


def test_readiness_when_the_judge_is_unhealthy_reports_the_status() -> None:
    backend, _ = backend_for(lambda _r: httpx2.Response(503))
    with pytest.raises(JudgeUnavailableError, match="503"):
        backend.ensure_ready()
