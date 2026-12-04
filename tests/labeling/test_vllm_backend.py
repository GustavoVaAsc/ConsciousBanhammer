import json
from collections.abc import Callable

import httpx2
import pytest

from banhammer.labeling import (
    MAX_LOGPROB_TOKENS,
    JudgeCompletion,
    JudgeModelSettings,
    JudgeRejectedError,
    JudgeReplyTruncatedError,
    JudgeRequest,
    JudgeResponseError,
    JudgeTransientError,
    JudgeUnavailableError,
    RulePairLabel,
    VllmJudgeBackend,
    read_label_logprobs,
)
from banhammer.labeling.constants import (
    LARGE_JUDGE_MODEL,
    LARGE_JUDGE_START_COMMAND,
    MAX_CHARACTERS_PER_TOKEN,
    MAX_SERVED_MODELS,
    SMALL_JUDGE_START_COMMAND,
    STOP_COMMAND,
)
from judge_double import MODEL, judge_model, labeling_settings, request_for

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
    backend = VllmJudgeBackend(
        labeling_settings(), api_key, judge_model(), httpx2.MockTransport(server)
    )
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
    models = serving(MODEL)

    def respond(request: httpx2.Request) -> httpx2.Response:
        return ok(request) if request.url.path.endswith("completions") else models(request)

    backend, server = backend_for(respond)
    backend.complete(request_for("!x"))
    backend.ensure_ready()
    expected = {"connect": 5.0, "read": 5.0, "write": 5.0, "pool": 5.0}
    assert [sent.extensions["timeout"] for sent in server.requests] == [expected] * 3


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
        httpx2.Response(200, json=completion_body(finish="content_filter")),
        httpx2.Response(200, json={**completion_body(), "usage": {}}),
        httpx2.Response(
            200,
            json={**completion_body(), "usage": {"prompt_tokens": -1, "completion_tokens": 1}},
        ),
    ],
    ids=["not-json", "no-choices", "null-content", "not-stopped", "no-usage", "negative-usage"],
)
def test_a_reply_that_is_not_a_completion_is_a_response_error_that_still_cost_a_call(
    response: httpx2.Response,
) -> None:
    backend, _ = backend_for(lambda _r: response)
    with pytest.raises(JudgeResponseError) as error:
        backend.complete(request_for("!x"))
    assert error.value.cost == 1.0


@pytest.mark.parametrize("details", ["x", [1], 5, True, None, {"cached_tokens": "x"}, {}])
def test_a_prompt_tokens_details_of_any_shape_never_makes_the_reply_unusable(
    details: object,
) -> None:
    body = completion_body()
    body["usage"] = {**body["usage"], "prompt_tokens_details": details}  # type: ignore[dict-item]
    backend, _ = backend_for(lambda _r: httpx2.Response(200, json=body))
    completion = backend.complete(request_for("!x"))
    assert completion.content == '{"is_bot_command": true}'
    assert completion.cached_prompt_tokens is None


def test_the_local_judge_never_stores_a_cached_figure_even_when_the_server_sends_one() -> None:
    body = completion_body()
    body["usage"] = {**body["usage"], "prompt_tokens_details": {"cached_tokens": 5}}  # type: ignore[dict-item]
    backend, _ = backend_for(lambda _r: httpx2.Response(200, json=body))
    assert backend.complete(request_for("!x")).cached_prompt_tokens is None


def test_a_reply_with_an_absurd_token_count_is_a_response_error_that_cost_a_call() -> None:
    body = completion_body()
    body["usage"] = {"prompt_tokens": 10_000_001, "completion_tokens": 7}
    backend, _ = backend_for(lambda _r: httpx2.Response(200, json=body))
    with pytest.raises(JudgeResponseError) as error:
        backend.complete(request_for("!x"))
    assert error.value.cost == 1.0


def test_extra_fields_of_the_server_are_ignored() -> None:
    body = {**completion_body(), "system_fingerprint": "x", "prompt_logprobs": None}
    backend, _ = backend_for(lambda _r: httpx2.Response(200, json=body))
    assert backend.complete(request_for("!x")).content == '{"is_bot_command": true}'


def serving(*ids: str) -> Callable[[httpx2.Request], httpx2.Response]:
    def respond(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/v1/models":
            return httpx2.Response(200, json={"object": "list", "data": [{"id": i} for i in ids]})
        return httpx2.Response(200)

    return respond


def test_readiness_checks_health_and_the_served_model_without_the_chat_endpoint() -> None:
    backend, server = backend_for(serving(MODEL))
    backend.ensure_ready()
    assert [(sent.method, str(sent.url)) for sent in server.requests] == [
        ("GET", "http://127.0.0.1:8000/health"),
        ("GET", "http://127.0.0.1:8000/v1/models"),
    ]


def test_readiness_when_another_model_is_served_names_both_and_the_swap_commands() -> None:
    backend, _ = backend_for(serving(LARGE_JUDGE_MODEL))
    with pytest.raises(JudgeUnavailableError) as error:
        backend.ensure_ready()
    message = str(error.value)
    assert LARGE_JUDGE_MODEL in message
    assert MODEL in message
    assert STOP_COMMAND in message
    assert SMALL_JUDGE_START_COMMAND in message
    assert "compose.judge-9b.yaml" not in message
    assert KEY not in message


def test_readiness_of_a_9b_stage_on_the_7b_names_the_override_command() -> None:
    server = Server(serving(MODEL))
    backend = VllmJudgeBackend(
        labeling_settings(),
        KEY,
        JudgeModelSettings(model=LARGE_JUDGE_MODEL, revision=judge_model().revision),
        httpx2.MockTransport(server),
    )
    with pytest.raises(JudgeUnavailableError) as error:
        backend.ensure_ready()
    assert LARGE_JUDGE_START_COMMAND in str(error.value)
    assert "-f compose.judge-9b.yaml" in str(error.value)


def test_a_huge_served_id_is_clipped_and_quoted_in_the_message() -> None:
    hostile = "\x1b[31m\n" * 5000
    backend, _ = backend_for(serving(hostile))
    with pytest.raises(JudgeUnavailableError) as error:
        backend.ensure_ready()
    assert len(str(error.value)) < 1000
    assert "\x1b" not in str(error.value)
    assert "\n" not in str(error.value)


def test_a_model_list_beyond_the_cap_is_unusable() -> None:
    backend, _ = backend_for(serving(*(f"m{i}" for i in range(MAX_SERVED_MODELS + 1))))
    with pytest.raises(JudgeUnavailableError, match="no model list"):
        backend.ensure_ready()


def test_a_model_without_a_known_compose_command_says_so_and_does_not_borrow_the_7b_one() -> None:
    server = Server(serving(MODEL))
    backend = VllmJudgeBackend(
        labeling_settings(),
        KEY,
        JudgeModelSettings(model="other/model", revision=judge_model().revision),
        httpx2.MockTransport(server),
    )
    with pytest.raises(JudgeUnavailableError, match="no compose command is known") as error:
        backend.ensure_ready()
    assert SMALL_JUDGE_START_COMMAND not in str(error.value)
    assert "other/model" in str(error.value)


def test_readiness_accepts_a_server_that_lists_the_model_among_others() -> None:
    backend, _ = backend_for(serving("other", MODEL))
    backend.ensure_ready()


@pytest.mark.parametrize(
    "reply",
    [httpx2.Response(503, text=MESSAGE_IN_BODY), httpx2.Response(200, text=MESSAGE_IN_BODY)],
)
def test_readiness_when_the_model_list_is_unusable_fails_without_quoting_the_body(
    reply: httpx2.Response,
) -> None:
    def respond(request: httpx2.Request) -> httpx2.Response:
        return reply if request.url.path == "/v1/models" else httpx2.Response(200)

    backend, _ = backend_for(respond)
    with pytest.raises(JudgeUnavailableError, match="/v1/models") as error:
        backend.ensure_ready()
    assert MESSAGE_IN_BODY not in str(error.value)


def test_readiness_when_the_model_list_cannot_be_fetched_is_unavailable() -> None:
    def respond(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/v1/models":
            raise httpx2.ReadTimeout("slow")
        return httpx2.Response(200)

    backend, _ = backend_for(respond)
    with pytest.raises(JudgeUnavailableError, match="ReadTimeout"):
        backend.ensure_ready()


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


def logprob_body(
    content: str = '{"verdict": "same"}', entries: list[dict[str, object]] | None = None
) -> dict[str, object]:
    default = [
        {"token": '{"verdict": "', "logprob": 0.0, "top_logprobs": []},
        {
            "token": "same",
            "logprob": -0.1,
            "bytes": [115],
            "top_logprobs": [
                {"token": "same", "logprob": -0.1, "bytes": [115]},
                {"token": "different", "logprob": -2.5, "bytes": [100]},
            ],
        },
        {"token": '"}', "logprob": 0.0, "top_logprobs": []},
    ]
    body = completion_body(content)
    logprobs = {"content": default if entries is None else entries}
    body["choices"] = [{**choice, "logprobs": logprobs} for choice in body["choices"]]
    return body


def test_a_request_with_logprobs_asks_the_server_and_returns_the_tokens() -> None:
    backend, server = backend_for(lambda _r: httpx2.Response(200, json=logprob_body()))
    request = request_for("!x").model_copy(update={"top_logprobs": 7})
    completion = backend.complete(request)
    body = json.loads(server.requests[0].content)
    assert body["logprobs"] is True
    assert body["top_logprobs"] == 7
    _, token, _ = completion.token_logprobs
    assert (token.token, token.logprob) == ("same", -0.1)
    assert [(a.token, a.logprob) for a in token.top] == [("same", -0.1), ("different", -2.5)]


def test_a_request_without_logprobs_sends_neither_field_and_returns_no_tokens() -> None:
    backend, server = backend_for(ok)
    completion = backend.complete(request_for("!x"))
    body = json.loads(server.requests[0].content)
    assert "logprobs" not in body
    assert "top_logprobs" not in body
    assert completion.token_logprobs == ()


@pytest.mark.parametrize(
    "body",
    [completion_body(), logprob_body(entries=[])],
    ids=["no-logprobs-key", "empty-content"],
)
def test_a_reply_without_the_logprobs_that_were_asked_for_is_a_charged_response_error(
    body: dict[str, object],
) -> None:
    backend, _ = backend_for(lambda _r: httpx2.Response(200, json=body))
    request = request_for("!x").model_copy(update={"top_logprobs": 5})
    with pytest.raises(JudgeResponseError, match="logprobs") as error:
        backend.complete(request)
    assert error.value.cost == 1.0


def character_limit(request: JudgeRequest) -> int:
    return request.max_tokens * MAX_CHARACTERS_PER_TOKEN


def test_a_reply_longer_than_the_request_can_hold_is_a_charged_response_error() -> None:
    request = request_for("!x")
    body = completion_body(content="[" * (character_limit(request) + 1))
    backend, _ = backend_for(lambda _r: httpx2.Response(200, json=body))
    with pytest.raises(JudgeResponseError, match="longer") as error:
        backend.complete(request)
    assert error.value.cost == 1.0


def test_a_reply_of_the_longest_size_the_request_allows_is_accepted() -> None:
    request = request_for("!x")
    body = completion_body(content=" " * character_limit(request))
    backend, _ = backend_for(lambda _r: httpx2.Response(200, json=body))
    assert len(backend.complete(request).content) == character_limit(request)


def test_the_character_limit_follows_the_max_tokens_of_the_request() -> None:
    length = character_limit(request_for("!x")) + 1
    long_reply = completion_body(content=" " * length)
    roomy = request_for("!x").model_copy(update={"max_tokens": 128})
    backend, _ = backend_for(lambda _r: httpx2.Response(200, json=long_reply))
    assert len(backend.complete(roomy).content) == length
    with pytest.raises(JudgeResponseError, match="longer"):
        backend.complete(request_for("!x"))


def test_a_reply_that_stopped_at_the_token_limit_is_a_truncation_that_still_cost_a_call() -> None:
    body = completion_body(finish="length")
    backend, _ = backend_for(lambda _r: httpx2.Response(200, json=body))
    with pytest.raises(JudgeReplyTruncatedError, match="token limit") as error:
        backend.complete(request_for("!x"))
    assert error.value.cost == 1.0


def test_a_logprob_that_is_not_finite_makes_the_reply_unusable() -> None:
    text = json.dumps(logprob_body()).replace("-0.1,", "-Infinity,", 1)
    backend, _ = backend_for(lambda _r: httpx2.Response(200, content=text))
    request = request_for("!x").model_copy(update={"top_logprobs": 5})
    with pytest.raises(JudgeResponseError):
        backend.complete(request)


def test_tokens_that_do_not_spell_the_answer_make_the_reply_unusable() -> None:
    body = logprob_body(content='{"verdict": "different"}')
    backend, _ = backend_for(lambda _r: httpx2.Response(200, json=body))
    request = request_for("!x").model_copy(update={"top_logprobs": 5})
    with pytest.raises(JudgeResponseError, match="spell") as error:
        backend.complete(request)
    assert error.value.cost == 1.0


def test_tokens_that_spell_the_answer_are_accepted() -> None:
    entries = [
        {"token": piece, "logprob": -0.1, "top_logprobs": []}
        for piece in ('{"', "verdict", '": "', "same", '"}')
    ]
    body = logprob_body(content='{"verdict": "same"}', entries=entries)
    backend, _ = backend_for(lambda _r: httpx2.Response(200, json=body))
    request = request_for("!x").model_copy(update={"top_logprobs": 5})
    assert len(backend.complete(request).token_logprobs) == 5


def oversized_entry(**changes: object) -> dict[str, object]:
    return {"token": '{"verdict": "same"}', "logprob": -0.1, "top_logprobs": []} | changes


@pytest.mark.parametrize(
    "entries",
    [
        [oversized_entry(logprob=0.3)],
        [oversized_entry(top_logprobs=[{"token": "a", "logprob": 2.0}])],
        [oversized_entry(top_logprobs=[{"token": "a", "logprob": -1.0}] * 21)],
        [oversized_entry(token="") for _ in range(65)],
    ],
    ids=["positive-logprob", "positive-alternative", "too-many-alternatives", "too-many-tokens"],
)
def test_a_reply_with_out_of_bounds_logprobs_is_a_charged_response_error(
    entries: list[dict[str, object]],
) -> None:
    body = logprob_body(entries=entries)
    backend, _ = backend_for(lambda _r: httpx2.Response(200, json=body))
    request = request_for("!x").model_copy(update={"top_logprobs": 5})
    with pytest.raises(JudgeResponseError) as error:
        backend.complete(request)
    assert error.value.cost == 1.0


REAL_TOKENS = (
    "{\n",
    " ",
    ' "',
    "v",
    "er",
    "dict",
    '":',
    ' "',
    "different",
    '"\n',
    "}",
    "<|im_end|>",
)
REAL_CONTENT = '{\n  "verdict": "different"\n}'


def real_entries(tokens: tuple[str, ...]) -> list[dict[str, object]]:
    return [
        {
            "token": piece,
            "logprob": -0.49 if piece == "different" else 0.0,
            "bytes": list(piece.encode()),
            "top_logprobs": [
                {"token": piece, "logprob": -0.49 if piece == "different" else 0.0, "bytes": []},
                {"token": "same", "logprob": -1.6, "bytes": [115]},
            ],
        }
        for piece in tokens
    ]


def complete_with(tokens: tuple[str, ...]) -> JudgeCompletion:
    body = logprob_body(content=REAL_CONTENT, entries=real_entries(tokens))
    backend, _ = backend_for(lambda _r: httpx2.Response(200, json=body))
    return backend.complete(request_for("!x").model_copy(update={"top_logprobs": 10}))


def test_the_real_reply_with_its_turn_end_token_is_accepted() -> None:
    assert complete_with(REAL_TOKENS).content == REAL_CONTENT


def test_trailing_special_tokens_are_not_stored() -> None:
    completion = complete_with((*REAL_TOKENS, "<|endoftext|>"))
    assert [token.token for token in completion.token_logprobs] == list(REAL_TOKENS[:-1])


def test_the_real_tokens_are_read_as_the_label_different() -> None:
    reading = read_label_logprobs(complete_with(REAL_TOKENS).token_logprobs, RulePairLabel)
    assert reading.chosen is RulePairLabel.DIFFERENT
    probabilities = reading.probabilities
    assert probabilities[RulePairLabel.DIFFERENT] > probabilities[RulePairLabel.SAME]


@pytest.mark.parametrize(
    "tokens",
    [
        (*REAL_TOKENS[:5], "<|im_end|>", *REAL_TOKENS[5:-1]),
        (*REAL_TOKENS, " extra"),
        (*REAL_TOKENS[:-1], " extra", "<|im_end|>"),
    ],
    ids=["special-in-the-middle", "text-after-the-special", "text-before-the-special"],
)
def test_a_special_token_in_the_middle_or_extra_text_is_a_charged_response_error(
    tokens: tuple[str, ...],
) -> None:
    with pytest.raises(JudgeResponseError, match="spell") as error:
        complete_with(tokens)
    assert error.value.cost == 1.0


def test_a_reply_of_only_an_end_of_turn_token_has_no_answer_and_is_a_charged_error() -> None:
    body = logprob_body(content="", entries=real_entries(("<|im_end|>",)))
    backend, _ = backend_for(lambda _r: httpx2.Response(200, json=body))
    with pytest.raises(JudgeResponseError, match="logprobs") as error:
        backend.complete(request_for("!x").model_copy(update={"top_logprobs": 10}))
    assert error.value.cost == 1.0


def test_a_request_without_top_logprobs_stores_no_tokens_even_if_the_server_sends_them() -> None:
    body = logprob_body(content=REAL_CONTENT, entries=real_entries(REAL_TOKENS))
    backend, server = backend_for(lambda _r: httpx2.Response(200, json=body))
    completion = backend.complete(request_for("!x"))
    assert completion.token_logprobs == ()
    assert "logprobs" not in json.loads(server.requests[0].content)


def test_label_alternatives_on_the_end_of_turn_token_change_nothing() -> None:
    entries = real_entries(REAL_TOKENS)
    entries[-1]["top_logprobs"] = [
        {"token": "same", "logprob": -0.01, "bytes": [115]},
        {"token": "different", "logprob": -9.0, "bytes": [100]},
    ]
    body = logprob_body(content=REAL_CONTENT, entries=entries)
    backend, _ = backend_for(lambda _r: httpx2.Response(200, json=body))
    request = request_for("!x").model_copy(update={"top_logprobs": 10})
    tokens = backend.complete(request).token_logprobs
    assert tokens == complete_with(REAL_TOKENS).token_logprobs
    assert read_label_logprobs(tokens, RulePairLabel).chosen is RulePairLabel.DIFFERENT


def test_the_cap_on_tokens_counts_the_end_of_turn_markers() -> None:
    tokens = ("a",) * (MAX_LOGPROB_TOKENS - 1) + ("<|im_end|>", "<|endoftext|>")
    body = logprob_body(content="a" * (MAX_LOGPROB_TOKENS - 1), entries=real_entries(tokens))
    backend, _ = backend_for(lambda _r: httpx2.Response(200, json=body))
    with pytest.raises(JudgeResponseError, match="not a chat completion") as error:
        backend.complete(request_for("!x").model_copy(update={"top_logprobs": 10}))
    assert error.value.cost == 1.0
