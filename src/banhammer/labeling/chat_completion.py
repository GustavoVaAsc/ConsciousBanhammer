"""The OpenAI-style chat exchange the HTTP judge backends share: request, status, reply (D24)."""

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass

import httpx2
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from banhammer.labeling.constants import (
    CHAT_COMPLETIONS_PATH,
    END_OF_TURN_MARKERS,
    MAX_CHARACTERS_PER_TOKEN,
    MAX_LOGPROB_TOKENS,
    MAX_REPLY_TOKEN_COUNT,
    MAX_SERVED_MODEL_ID_CHARACTERS,
    MAX_TOP_LOGPROBS,
    OK_STATUS_CODE,
    RATE_LIMIT_STATUS_CODE,
    REJECTED_INPUT_STATUS_CODES,
    RETRY_AFTER_HEADER,
    RETRYABLE_STATUS_CODES,
    SERVER_ERROR_STATUS_MIN,
)
from banhammer.labeling.errors import (
    JudgeRejectedError,
    JudgeReplyTruncatedError,
    JudgeResponseError,
    JudgeTransientError,
    JudgeUnavailableError,
)
from banhammer.labeling.records import GeneratedToken, JudgeRequest, TokenAlternative

ANSWER_SCHEMA_NAME = "answer"
STOP_REASON = "stop"
TRUNCATED_FINISH_REASON = "length"


class _PromptDetails(BaseModel):
    """The prompt-cache figure of a reply, which is optional and only read when it makes sense."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    cached_tokens: int | None = None

    @field_validator("cached_tokens", mode="before")
    @classmethod
    def _unknown_unless_a_count(cls, value: object) -> int | None:
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
        return None


class _Usage(BaseModel):
    """The token counts of a reply, and its cost in dollars when the server reports one.

    The server's other fields are ignored on purpose. A token count above `MAX_REPLY_TOKEN_COUNT`
    makes the reply unusable (it is charged and stored like any unusable reply), so no absurd
    integer reaches a ledger line. The prompt-cache figure is optional, and every rule that makes
    it unknown (None, never 0) is here: `prompt_tokens_details` that is not an object, a
    `cached_tokens` that is missing, null, not a count, negative or above `prompt_tokens`.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    prompt_tokens: int = Field(ge=0, le=MAX_REPLY_TOKEN_COUNT)
    completion_tokens: int = Field(ge=0, le=MAX_REPLY_TOKEN_COUNT)
    cost: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    prompt_tokens_details: _PromptDetails | None = None

    @field_validator("prompt_tokens_details", mode="before")
    @classmethod
    def _unknown_unless_an_object(cls, value: object) -> object:
        return value if isinstance(value, Mapping) else None

    @property
    def cached_prompt_tokens(self) -> int | None:
        """The tokens served from the provider's prompt cache, or None when that is unknown."""
        cached = self.prompt_tokens_details.cached_tokens if self.prompt_tokens_details else None
        return cached if cached is not None and cached <= self.prompt_tokens else None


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

    Servers add fields to their replies between versions, so unknown keys are ignored here,
    unlike in the records the project owns.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    choices: tuple[_Choice, ...]
    usage: _Usage
    provider: str | None = Field(default=None, max_length=MAX_SERVED_MODEL_ID_CHARACTERS)


@dataclass(frozen=True)
class ChatAnswer:
    """What one exchange returned: the answer text, the usage, the wall time and the logprobs.

    `cost` is what the server reported in dollars, or None when it reports none, and `provider`
    the name of the provider that served the reply, or None when the reply names none.
    `cached_prompt_tokens` is the provider's prompt-cache figure, None when it gives none or one
    that cannot be (unknown, not zero).
    """

    content: str
    prompt_tokens: int
    completion_tokens: int
    cost: float | None
    provider: str | None
    cached_prompt_tokens: int | None
    seconds: float
    token_logprobs: tuple[GeneratedToken, ...]


def _retry_after(response: httpx2.Response) -> float | None:
    """The seconds of a numeric `Retry-After` header, or None when it is missing or not a number.

    An HTTP date is not read: the delay of the client's own backoff applies then.
    """
    try:
        seconds = float(response.headers.get(RETRY_AFTER_HEADER, ""))
    except ValueError:
        return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


class ChatExchange:
    """Sends one chat request with a JSON schema for the answer and reads the reply.

    A request with `top_logprobs` above zero also asks for the log-probabilities of the generated
    tokens and their alternatives, which come back in `ChatAnswer.token_logprobs`; a reply that
    lacks them, or whose tokens do not spell its answer, is unusable. The client's timeout bounds
    every request. Errors name the status or the exception class, never a reply body, so neither
    the key nor message text reaches an exception or a log. A reply that reached the server but is
    unusable is charged what the server reported for it, or `unusable_cost` when the reply says
    nothing. A call that failed in transit or was refused (`JudgeTransientError`,
    `JudgeRejectedError`) carries `failure_cost`: 0 for a local judge, the most one call may cost
    for a paid API, where such a call may still have been billed.
    """

    def __init__(
        self,
        client: httpx2.Client,
        key_variable: str,
        unusable_cost: float,
        failure_cost: float = 0.0,
    ) -> None:
        """Take the client, the key variable, and the costs of unreadable replies and failures."""
        self._client = client
        self._key_variable = key_variable
        self._unusable_cost = unusable_cost
        self._failure_cost = failure_cost

    def exchange(
        self, request: JudgeRequest, extra_fields: Mapping[str, object] | None = None
    ) -> ChatAnswer:
        """Send `request` once, with `extra_fields` added to its body, and read the reply.

        Raises:
            JudgeTransientError: Timeout, lost connection, or a 408, 429 or 5xx status.
            JudgeRejectedError: The judge refused this input (400, 413 or 422), which a repeat
                cannot fix and which says nothing about the next input.
            JudgeUnavailableError: Any other non-200 status (a bad key, a wrong model name),
                which stops every call, not only this one.
            JudgeReplyTruncatedError: The reply stopped at the `max_tokens` of the request.
            JudgeResponseError: The reply is not a finished completion, is longer than
                `max_tokens` times `MAX_CHARACTERS_PER_TOKEN` characters, or lacks the logprobs
                the request asked for.
        """
        started = time.monotonic()
        response = self._post(request, extra_fields or {})
        seconds = time.monotonic() - started
        self._raise_for_status(response)
        reply, answer_tokens = self._parse(
            response,
            with_logprobs=request.top_logprobs > 0,
            max_characters=request.max_tokens * MAX_CHARACTERS_PER_TOKEN,
        )
        return ChatAnswer(
            content=reply.choices[0].message.content,
            prompt_tokens=reply.usage.prompt_tokens,
            completion_tokens=reply.usage.completion_tokens,
            cost=reply.usage.cost,
            provider=reply.provider,
            cached_prompt_tokens=reply.usage.cached_prompt_tokens,
            seconds=seconds,
            token_logprobs=self._token_logprobs(answer_tokens),
        )

    def _post(self, request: JudgeRequest, extra_fields: Mapping[str, object]) -> httpx2.Response:
        body: dict[str, object] = {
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
            return self._client.post(CHAT_COMPLETIONS_PATH, json=body | dict(extra_fields))
        except httpx2.RequestError as error:
            message = f"judge call failed: {type(error).__name__}"
            raise JudgeTransientError(message, cost=self._failure_cost) from None

    def _raise_for_status(self, response: httpx2.Response) -> None:
        status = response.status_code
        if status == OK_STATUS_CODE:
            return
        if status in RETRYABLE_STATUS_CODES or status >= SERVER_ERROR_STATUS_MIN:
            message = f"judge call failed with status {status}"
            raise JudgeTransientError(
                message,
                cost=self._failure_cost,
                rate_limited=status == RATE_LIMIT_STATUS_CODE,
                retry_after=_retry_after(response),
            )
        if status in REJECTED_INPUT_STATUS_CODES:
            message = f"judge refused the input with status {status}"
            raise JudgeRejectedError(message, cost=self._failure_cost)
        message = (
            f"judge refused the call with status {status}; "
            f"check {self._key_variable} and the model name"
        )
        raise JudgeUnavailableError(message)

    def _parse(
        self, response: httpx2.Response, *, with_logprobs: bool, max_characters: int
    ) -> tuple[_ChatReply, tuple[_TokenEntry, ...]]:
        try:
            reply = _ChatReply.model_validate_json(response.content)
        except ValidationError:
            message = "judge reply is not a chat completion"
            raise JudgeResponseError(message, cost=self._unusable_cost) from None
        cost = self._unusable_cost if reply.usage.cost is None else reply.usage.cost
        if reply.choices and reply.choices[0].finish_reason == TRUNCATED_FINISH_REASON:
            message = "judge reply stopped at the token limit of the request"
            raise JudgeReplyTruncatedError(message, cost=cost, provider=reply.provider)
        if not reply.choices or reply.choices[0].finish_reason != STOP_REASON:
            message = "judge reply holds no finished answer"
            raise JudgeResponseError(message, cost=cost, provider=reply.provider)
        choice = reply.choices[0]
        if len(choice.message.content) > max_characters:
            message = f"judge reply is longer than {max_characters} characters"
            raise JudgeResponseError(message, cost=cost, provider=reply.provider)
        if not with_logprobs:
            return reply, ()
        answer_tokens = self._answer_entries(choice)
        self._require_tokens_spell(answer_tokens, choice.message.content, cost, reply.provider)
        return reply, answer_tokens

    @staticmethod
    def _require_tokens_spell(
        answer_tokens: tuple[_TokenEntry, ...], content: str, cost: float, provider: str | None
    ) -> None:
        if not answer_tokens:
            message = "judge reply holds no logprobs of its answer although the request asked"
            raise JudgeResponseError(message, cost=cost, provider=provider)
        if "".join(entry.token for entry in answer_tokens) != content:
            message = "the tokens of the judge reply do not spell its answer"
            raise JudgeResponseError(message, cost=cost, provider=provider)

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
