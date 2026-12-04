"""Judge backend for one hosted model on OpenRouter, pinned to one provider (D43, D24)."""

import httpx2

from banhammer.core.text import clip
from banhammer.labeling.chat_completion import ChatExchange
from banhammer.labeling.constants import OPENROUTER_API_KEY_VARIABLE
from banhammer.labeling.errors import (
    JudgeResponseError,
    JudgeStopRunError,
    JudgeUnavailableError,
)
from banhammer.labeling.records import JudgeCompletion, JudgeRequest
from banhammer.labeling.settings import HostedModelSettings, OpenRouterSettings


class OpenRouterJudgeBackend:
    """Calls the chat endpoint of OpenRouter for one model, one provider and no data retention.

    The request is the OpenAI-style one of `ChatExchange` (JSON schema for the answer, logprobs
    when asked) plus the routing fields of `_routing_fields`, the one place that decides how a
    call is routed: the provider is pinned with no fallback, only providers that support every
    parameter of the request and the pinned quantization are eligible, zero data retention is
    required, data collection is denied, and reasoning is off. A request for another model than
    the configured one is refused, so the pin never applies to a model it was not made for, and a
    reply that names another provider than the pinned one is refused too.

    Every call that may have been billed reaches the ledger at a cost the dollar stop can trust.
    A reply costs what OpenRouter reports in `usage.cost`. A call that failed in transit or was
    refused is charged `max_call_cost_usd`, the most one call may cost, because it may still have
    been billed. A reply that reports no cost or a cost of zero, that reports more than the most
    one call may cost, or that comes from another provider is recorded (at `max_call_cost_usd`
    at least) and stops the run with `JudgeStopRunError`: the dollar stop cannot hold past it.
    The dollar stop holds only because calls are sequential: the budget is checked before a call
    and charged after it, with nothing reserved for calls in flight, so a concurrent caller could
    pass the cap by one call per worker. Do not call this backend from several threads.
    The key is sent as a bearer token to the one host of the settings (`OpenRouterSettings`
    rejects any other), proxies from the environment are not used, and errors name the status,
    the exception class or an amount, never a reply body, so neither the key nor message text
    reaches an exception or a log. Readiness is only that the key is set: the models endpoint
    of OpenRouter lists every model and says nothing about this provider, so the first call is
    the check of the model, the provider and the account.
    """

    def __init__(
        self,
        settings: OpenRouterSettings,
        api_key: str | None,
        model: HostedModelSettings,
        transport: httpx2.BaseTransport | None = None,
    ) -> None:
        """Build the client for the hosted `model`; a missing key is reported by `ensure_ready`."""
        self._model = model
        self._api_key = api_key
        self._max_call_cost = settings.max_call_cost_usd
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx2.Client(
            base_url=settings.base_url,
            headers=headers,
            timeout=httpx2.Timeout(settings.timeout),
            trust_env=False,
            transport=transport,
        )
        self._exchange = ChatExchange(
            self._client,
            OPENROUTER_API_KEY_VARIABLE,
            unusable_cost=self._max_call_cost,
            failure_cost=self._max_call_cost,
        )

    def close(self) -> None:
        """Close the connections."""
        self._client.close()

    def ensure_ready(self) -> None:
        """Check that the key is set; nothing else can be checked without a call.

        Raises:
            JudgeUnavailableError: No key, with how to set it.
        """
        if not self._api_key:
            message = (
                f"{OPENROUTER_API_KEY_VARIABLE} is not set: put it in .env and run with "
                "`uv run --env-file .env`"
            )
            raise JudgeUnavailableError(message)

    def complete(self, request: JudgeRequest) -> JudgeCompletion:
        """Send `request` once and return the raw answer with its cost in dollars.

        Raises:
            JudgeUnavailableError: The request is for another model, or the status is a refusal
                of the call itself (a bad key, no credit, no provider serves the request).
            JudgeTransientError, JudgeRejectedError: The call failed or was refused; each carries
                `max_call_cost_usd` as its possible cost.
            JudgeReplyTruncatedError, JudgeResponseError: The reply is unusable; it is charged
                what OpenRouter reported for it, or `max_call_cost_usd` when that is nothing.
            JudgeStopRunError: The reply reports no cost, a zero cost or a cost above
                `max_call_cost_usd`, or names another provider; the run must stop.
        """
        if request.model != self._model.model:
            message = f"the request is for {clip(request.model)}, not for the configured model"
            raise JudgeUnavailableError(message)
        try:
            answer = self._exchange.exchange(request, self._routing_fields())
        except JudgeResponseError as failure:
            raise self._with_a_trusted_cost(failure) from failure
        cost = self._trusted_cost(answer.cost)
        if answer.provider != self._model.provider_name:
            raise self._from_another_provider(answer.provider or "", cost)
        return JudgeCompletion(
            content=answer.content,
            prompt_tokens=answer.prompt_tokens,
            completion_tokens=answer.completion_tokens,
            cost=cost,
            cached_prompt_tokens=answer.cached_prompt_tokens,
            seconds=answer.seconds,
            token_logprobs=answer.token_logprobs,
        )

    def _trusted_cost(self, reported: float | None) -> float:
        if not reported:
            message = (
                "OpenRouter reported no cost, or a cost of zero, for a call, so the dollar stop "
                f"cannot hold; recorded at {self._max_call_cost:g} USD and the run stops"
            )
            raise JudgeStopRunError(message, cost=self._max_call_cost)
        if reported > self._max_call_cost:
            raise self._over_the_cap(reported)
        return reported

    def _with_a_trusted_cost(self, failure: JudgeResponseError) -> JudgeResponseError:
        if failure.cost > self._max_call_cost:
            return self._over_the_cap(failure.cost)
        cost = failure.cost or self._max_call_cost
        if failure.provider is not None and failure.provider != self._model.provider_name:
            return self._from_another_provider(failure.provider, cost)
        if cost == failure.cost:
            return failure
        return type(failure)(str(failure), cost=cost, provider=failure.provider)

    def _from_another_provider(self, served: str, cost: float) -> JudgeStopRunError:
        charged = max(cost, self._max_call_cost)
        message = (
            f"the reply names the provider {clip(served)!r}, not the pinned one; "
            f"recorded at {charged:g} USD and the run stops"
        )
        return JudgeStopRunError(message, cost=charged)

    def _over_the_cap(self, reported: float) -> JudgeStopRunError:
        message = (
            f"a call cost {reported:g} USD, above the {self._max_call_cost:g} USD that "
            "openrouter.max_call_cost_usd allows for one; recorded and the run stops"
        )
        return JudgeStopRunError(message, cost=reported)

    def _routing_fields(self) -> dict[str, object]:
        return {
            "provider": {
                "order": [self._model.provider],
                "quantizations": [self._model.quantization],
                "allow_fallbacks": False,
                "require_parameters": True,
                "zdr": True,
                "data_collection": "deny",
            },
            "reasoning": {"effort": "none"},
        }
