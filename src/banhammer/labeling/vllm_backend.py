"""Judge backend for the local vLLM server behind the judge proxy (D3, D6)."""

import time

import httpx2
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from banhammer.labeling.constants import (
    API_KEY_VARIABLE,
    CHAT_COMPLETIONS_PATH,
    HEALTH_PATH,
    LOCAL_CALL_COST,
    OK_STATUS_CODE,
    REJECTED_INPUT_STATUS_CODES,
    RETRYABLE_STATUS_CODES,
    SERVER_ERROR_STATUS_MIN,
)
from banhammer.labeling.errors import (
    JudgeRejectedError,
    JudgeResponseError,
    JudgeTransientError,
    JudgeUnavailableError,
)
from banhammer.labeling.records import JudgeCompletion, JudgeRequest
from banhammer.labeling.settings import LabelingSettings

START_COMMAND = "docker compose --profile judge up -d --wait --wait-timeout 1500"
ANSWER_SCHEMA_NAME = "answer"
STOP_REASON = "stop"


class _Usage(BaseModel):
    """The token counts of a reply; the server's other fields are ignored on purpose."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)


class _Message(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    content: str


class _Choice(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    message: _Message
    finish_reason: str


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

    Every request has the timeout of the settings. The key is sent as a bearer token to the
    local proxy only (`LabelingSettings` rejects any other host), proxies from the environment
    are not used, and errors name the status or the exception class, never a reply body, so
    neither the key nor message text reaches an exception or a log.
    """

    def __init__(
        self,
        settings: LabelingSettings,
        api_key: str | None,
        transport: httpx2.BaseTransport | None = None,
    ) -> None:
        """Build the client; a missing key is reported by `ensure_ready`, not here."""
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
        """Check that the key is set and that the judge answers its health endpoint.

        Raises:
            JudgeUnavailableError: No key, no answer, or an unhealthy status, with how to fix it.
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
                f"start it with `{START_COMMAND}` and open the SSH tunnel if it runs elsewhere"
            )
            raise JudgeUnavailableError(message) from None
        if response.status_code != OK_STATUS_CODE:
            message = f"judge at {self._base_url} reports status {response.status_code} on /health"
            raise JudgeUnavailableError(message)

    def complete(self, request: JudgeRequest) -> JudgeCompletion:
        """Send `request` once and return the raw answer with its usage.

        Raises:
            JudgeTransientError: Timeout, lost connection, or a 408, 429 or 5xx status.
            JudgeRejectedError: The judge refused this input (400, 413 or 422), which a repeat
                cannot fix and which says nothing about the next input.
            JudgeUnavailableError: Any other non-200 status (a bad key, a wrong model name),
                which stops every call, not only this one.
            JudgeResponseError: The reply is not a finished completion; it is charged as a call.
        """
        started = time.monotonic()
        response = self._post(request)
        seconds = time.monotonic() - started
        self._raise_for_status(response)
        reply = self._parse(response)
        return JudgeCompletion(
            content=reply.choices[0].message.content,
            prompt_tokens=reply.usage.prompt_tokens,
            completion_tokens=reply.usage.completion_tokens,
            cost=LOCAL_CALL_COST,
            seconds=seconds,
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
    def _parse(response: httpx2.Response) -> _ChatReply:
        try:
            reply = _ChatReply.model_validate_json(response.content)
        except ValidationError:
            message = "judge reply is not a chat completion"
            raise JudgeResponseError(message, cost=LOCAL_CALL_COST) from None
        if not reply.choices or reply.choices[0].finish_reason != STOP_REASON:
            message = "judge reply holds no finished answer"
            raise JudgeResponseError(message, cost=LOCAL_CALL_COST)
        return reply
