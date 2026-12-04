"""Judge backend for the local vLLM server behind the judge proxy (D3, D6)."""

import httpx2
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from banhammer.core.text import clip, clip_all
from banhammer.labeling.chat_completion import ChatExchange
from banhammer.labeling.constants import (
    API_KEY_VARIABLE,
    HEALTH_PATH,
    JUDGE_START_COMMANDS,
    LOCAL_CALL_COST,
    MAX_SERVED_MODEL_ID_CHARACTERS,
    MAX_SERVED_MODELS,
    MODELS_PATH,
    OK_STATUS_CODE,
    STOP_COMMAND,
)
from banhammer.labeling.errors import JudgeUnavailableError
from banhammer.labeling.records import JudgeCompletion, JudgeRequest
from banhammer.labeling.settings import JudgeCallSettings, JudgeModelSettings


class _ServedModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    id: str = Field(max_length=MAX_SERVED_MODEL_ID_CHARACTERS)


class _ServedModels(BaseModel):
    """The part of the `/v1/models` reply the client reads: the ids of the served models."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    data: tuple[_ServedModel, ...] = Field(max_length=MAX_SERVED_MODELS)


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
        self._exchange = ChatExchange(self._client, API_KEY_VARIABLE, LOCAL_CALL_COST)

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
        answer = self._exchange.exchange(request)
        return JudgeCompletion(
            content=answer.content,
            prompt_tokens=answer.prompt_tokens,
            completion_tokens=answer.completion_tokens,
            cost=LOCAL_CALL_COST,
            seconds=answer.seconds,
            token_logprobs=answer.token_logprobs,
        )
