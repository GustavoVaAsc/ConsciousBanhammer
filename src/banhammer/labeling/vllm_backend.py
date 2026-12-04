"""Judge backend for the local vLLM server behind the judge proxy (D3, D6)."""

import time

import httpx2
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from banhammer.core.text import clip, clip_all
from banhammer.labeling.constants import (
    API_KEY_VARIABLE,
    CHAT_COMPLETIONS_PATH,
    END_OF_TURN_MARKERS,
    HEALTH_PATH,
    JUDGE_START_COMMANDS,
    LOCAL_CALL_COST,
    MAX_CHARACTERS_PER_TOKEN,
    MAX_LOGPROB_TOKENS,
    MAX_SERVED_MODEL_ID_CHARACTERS,
    MAX_SERVED_MODELS,
    MAX_TOP_LOGPROBS,
    MODELS_PATH,
    OK_STATUS_CODE,
    REJECTED_INPUT_STATUS_CODES,
    RETRYABLE_STATUS_CODES,
    SERVER_ERROR_STATUS_MIN,
    STOP_COMMAND,
)
from banhammer.labeling.errors import (
    JudgeRejectedError,
    JudgeReplyTruncatedError,
    JudgeResponseError,
    JudgeTransientError,
    JudgeUnavailableError,
)
from banhammer.labeling.records import (
    GeneratedToken,
    JudgeCompletion,
    JudgeRequest,
    TokenAlternative,
)
from banhammer.labeling.settings import JudgeCallSettings, JudgeModelSettings

ANSWER_SCHEMA_NAME = "answer"
STOP_REASON = "stop"
TRUNCATED_FINISH_REASON = "length"


class _Usage(BaseModel):
    """The token counts of a reply; the server's other fields are ignored on purpose."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)


class _ServedModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    id: str = Field(max_length=MAX_SERVED_MODEL_ID_CHARACTERS)


class _ServedModels(BaseModel):
    """The part of the `/v1/models` reply the client reads: the ids of the served models."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    data: tuple[_ServedModel, ...] = Field(max_length=MAX_SERVED_MODELS)


class _Message(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    content: str


class _Alternative(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    token: str
    logprob: float = Field(le=0, allow_inf_nan=False)


class _TokenEntry(_Alternative):
    top_logprobs: tuple[_Alternative, ...] = Field(max_length=MAX_TOP_LOGPROBS)


class _Logprobs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    content: tuple[_TokenEntry, ...] | None = Field(default=None, max_length=MAX_LOGPROB_TOKENS)


class _Choice(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    message: _Message
    finish_reason: str
    logprobs: _Logprobs | None = None


class _ChatReply(BaseModel):
    """The part of an OpenAI-compatible reply the client reads.

    vLLM adds fields to its replies between versions, so unknown keys are ignored here, unlike
    in the records the project owns.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    choices: tuple[_Choice, ...]
    usage: _Usage


class VllmJudgeBackend:
    """Calls the OpenAI-compatible chat endpoint of vLLM with a JSON schema for the answer.

    A request with `top_logprobs` above zero also asks for the log-probabilities of the generated
    tokens and their alternatives, which come back in `JudgeCompletion.token_logprobs`; a reply
    that lacks them, or whose tokens do not spell its answer, is unusable. Every request has the
    timeout of the settings. The key is sent as a bearer token to the local proxy only
    (`JudgeCallSettings` rejects any other host), proxies from the environment are not used, and
    errors name the status or the exception class, never a reply body, so neither the key nor
    message text reaches an exception or a log.
    """

    def __init__(
        self,
        settings: JudgeCallSettings,
        api_key: str | None,
        model: JudgeModelSettings,
        transport: httpx2.BaseTransport | None = None,
    ) -> None:
        """Build the client for the stage configured with `model`.

        A missing key, or a judge that serves another model, is reported by `ensure_ready`.
        """
        self._model = model.model
        self._base_url = settings.judge_url
        self._api_key = api_key
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx2.Client(
            base_url=settings.judge_url,
            headers=headers,
            timeout=httpx2.Timeout(settings.timeout),
            trust_env=False,
            transport=transport,
        )

    def close(self) -> None:
        """Close the connections."""
        self._client.close()

    def ensure_ready(self) -> None:
        """Check the key, the health endpoint and that the judge serves the configured model.

        Only one judge is served at a time (D27), so a stage whose model is not the served one
        fails here, before any call, naming both models and the command that serves its own.

        Raises:
            JudgeUnavailableError: No key, no answer, an unhealthy status, or another model
                served, with how to fix it.
        """
        if not self._api_key:
            message = (
                f"{API_KEY_VARIABLE} is not set: put it in .env and run with "
                "`uv run --env-file .env`"
            )
            raise JudgeUnavailableError(message)
        try:
            response = self._client.get(HEALTH_PATH)
        except httpx2.TransportError as error:
            message = (
                f"judge not reachable at {self._base_url} ({type(error).__name__}); "
                f"{self._start_advice()} and open the SSH tunnel "
                "if it runs elsewhere"
            )
            raise JudgeUnavailableError(message) from None
        if response.status_code != OK_STATUS_CODE:
            message = f"judge at {self._base_url} reports status {response.status_code} on /health"
            raise JudgeUnavailableError(message)
        self._require_served_model()

    def _start_advice(self) -> str:
        command = JUDGE_START_COMMANDS.get(self._model)
        if command is None:
            return f"no compose command is known for {clip(self._model)}"
        return f"start it with `{command}`"

    def _require_served_model(self) -> None:
        try:
            response = self._client.get(MODELS_PATH)
        except httpx2.TransportError as error:
            message = f"judge at {self._base_url} failed on {MODELS_PATH}: {type(error).__name__}"
            raise JudgeUnavailableError(message) from None
        if response.status_code != OK_STATUS_CODE:
            message = (
                f"judge at {self._base_url} reports status {response.status_code} on {MODELS_PATH}"
            )
            raise JudgeUnavailableError(message)
        try:
            served = [item.id for item in _ServedModels.model_validate_json(response.content).data]
        except ValidationError:
            message = f"judge at {self._base_url} gave no model list on {MODELS_PATH}"
            raise JudgeUnavailableError(message) from None
        if self._model not in served:
            message = (
                f"judge at {self._base_url} serves {clip_all(served) or 'no model'}, but this "
                f"stage is configured for {clip(self._model)}; stop it with `{STOP_COMMAND}`, "
                f"then {self._start_advice()}"
            )
            raise JudgeUnavailableError(message)

    def complete(self, request: JudgeRequest) -> JudgeCompletion:
        """Send `request` once and return the raw answer with its usage.

        Raises:
            JudgeTransientError: Timeout, lost connection, or a 408, 429 or 5xx status.
            JudgeRejectedError: The judge refused this input (400, 413 or 422), which a repeat
                cannot fix and which says nothing about the next input.
            JudgeUnavailableError: Any other non-200 status (a bad key, a wrong model name),
                which stops every call, not only this one.
            JudgeReplyTruncatedError: The reply stopped at the `max_tokens` of the request.
            JudgeResponseError: The reply is not a finished completion, is longer than
                `max_tokens` times `MAX_CHARACTERS_PER_TOKEN` characters, or lacks the logprobs the
                request asked for; it is charged as a call.
        """
        started = time.monotonic()
        response = self._post(request)
        seconds = time.monotonic() - started
        self._raise_for_status(response)
        reply, answer_tokens = self._parse(
            response,
            with_logprobs=request.top_logprobs > 0,
            max_characters=request.max_tokens * MAX_CHARACTERS_PER_TOKEN,
        )
        return JudgeCompletion(
            content=reply.choices[0].message.content,
            prompt_tokens=reply.usage.prompt_tokens,
            completion_tokens=reply.usage.completion_tokens,
            cost=LOCAL_CALL_COST,
            seconds=seconds,
            token_logprobs=self._token_logprobs(answer_tokens),
        )

    def _post(self, request: JudgeRequest) -> httpx2.Response:
        body = {
            "model": request.model,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.user},
            ],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": ANSWER_SCHEMA_NAME,
                    "schema": request.response_schema,
                    "strict": True,
                },
            },
        }
        if request.top_logprobs:
            body |= {"logprobs": True, "top_logprobs": request.top_logprobs}
        try:
            return self._client.post(CHAT_COMPLETIONS_PATH, json=body)
        except httpx2.TransportError as error:
            message = f"judge call failed: {type(error).__name__}"
            raise JudgeTransientError(message) from None

    @staticmethod
    def _raise_for_status(response: httpx2.Response) -> None:
        status = response.status_code
        if status == OK_STATUS_CODE:
            return
        if status in RETRYABLE_STATUS_CODES or status >= SERVER_ERROR_STATUS_MIN:
            message = f"judge call failed with status {status}"
            raise JudgeTransientError(message)
        if status in REJECTED_INPUT_STATUS_CODES:
            message = f"judge refused the input with status {status}"
            raise JudgeRejectedError(message)
        message = (
            f"judge refused the call with status {status}; "
            f"check {API_KEY_VARIABLE} and the model name"
        )
        raise JudgeUnavailableError(message)

    @staticmethod
    def _parse(
        response: httpx2.Response, *, with_logprobs: bool, max_characters: int
    ) -> tuple[_ChatReply, tuple[_TokenEntry, ...]]:
        try:
            reply = _ChatReply.model_validate_json(response.content)
        except ValidationError:
            message = "judge reply is not a chat completion"
            raise JudgeResponseError(message, cost=LOCAL_CALL_COST) from None
        if reply.choices and reply.choices[0].finish_reason == TRUNCATED_FINISH_REASON:
            message = "judge reply stopped at the token limit of the request"
            raise JudgeReplyTruncatedError(message, cost=LOCAL_CALL_COST)
        if not reply.choices or reply.choices[0].finish_reason != STOP_REASON:
            message = "judge reply holds no finished answer"
            raise JudgeResponseError(message, cost=LOCAL_CALL_COST)
        choice = reply.choices[0]
        if len(choice.message.content) > max_characters:
            message = f"judge reply is longer than {max_characters} characters"
            raise JudgeResponseError(message, cost=LOCAL_CALL_COST)
        if not with_logprobs:
            return reply, ()
        answer_tokens = VllmJudgeBackend._answer_entries(choice)
        VllmJudgeBackend._require_tokens_spell(answer_tokens, choice.message.content)
        return reply, answer_tokens

    @staticmethod
    def _require_tokens_spell(answer_tokens: tuple[_TokenEntry, ...], content: str) -> None:
        if not answer_tokens:
            message = "judge reply holds no logprobs of its answer although the request asked"
            raise JudgeResponseError(message, cost=LOCAL_CALL_COST)
        if "".join(entry.token for entry in answer_tokens) != content:
            message = "the tokens of the judge reply do not spell its answer"
            raise JudgeResponseError(message, cost=LOCAL_CALL_COST)

    @staticmethod
    def _answer_entries(choice: _Choice) -> tuple[_TokenEntry, ...]:
        """The generated tokens without the end-of-turn markers that close them."""
        entries = choice.logprobs.content if choice.logprobs and choice.logprobs.content else ()
        length = len(entries)
        while length and entries[length - 1].token in END_OF_TURN_MARKERS:
            length -= 1
        return entries[:length]

    @staticmethod
    def _token_logprobs(answer_tokens: tuple[_TokenEntry, ...]) -> tuple[GeneratedToken, ...]:
        return tuple(
            GeneratedToken(
                token=entry.token,
                logprob=entry.logprob,
                top=tuple(
                    TokenAlternative(token=alternative.token, logprob=alternative.logprob)
                    for alternative in entry.top_logprobs
                ),
            )
            for entry in answer_tokens
        )
