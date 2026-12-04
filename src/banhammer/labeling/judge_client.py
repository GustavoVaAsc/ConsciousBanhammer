"""The judge client: call cache, budget, retries and validation around a backend (D24)."""

import json
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from pydantic import BaseModel, ValidationError

from banhammer.labeling.backend import JudgeBackend
from banhammer.labeling.budget import Budget
from banhammer.labeling.call_cache import CallCache
from banhammer.labeling.errors import (
    CallCacheError,
    JudgeAttemptsExhaustedError,
    JudgeError,
    JudgeRejectedError,
    JudgeReplyTruncatedError,
    JudgeResponseError,
    JudgeStopRunError,
    JudgeTransientError,
    JudgeTruncatedError,
)
from banhammer.labeling.records import (
    CachedCall,
    CallOutcome,
    GeneratedToken,
    JudgeCompletion,
    JudgeRequest,
)
from banhammer.labeling.settings import JudgeRetrySettings

UNUSABLE_CONTENT = ""
KEY_ID_LENGTH = 12

logger = logging.getLogger(__name__)


def _reject_repeated_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        message = "a JSON object repeats a key"
        raise ValueError(message)
    return dict(pairs)


@dataclass(frozen=True)
class JudgeAnswer[ResponseT: BaseModel]:
    """A validated answer, whether it came from the cache, and its token logprobs if asked for.

    `prompt_tokens` and `cached_prompt_tokens` are those of the stored call, which for an answer
    from the cache is the call that was paid for; the second is None when it is unknown.
    """

    parsed: ResponseT
    from_cache: bool
    token_logprobs: tuple[GeneratedToken, ...] = ()
    prompt_tokens: int = 0
    cached_prompt_tokens: int | None = None


@dataclass(frozen=True)
class JudgeUsage:
    """What the judge cost so far.

    `cache_calls_total` is the budget's total for this model, commit and prompt version,
    `calls_this_run` what this run added, and `transient_failures` how many calls failed in a way
    a repeat may fix (these are charged only when the backend says the call may have been billed).
    """

    cache_calls_total: float
    calls_this_run: float
    transient_failures: int


class JudgeClient:
    """Every judge call goes through here (H16, D24).

    A request is answered from the cache when its key is there. Otherwise the budget is checked,
    the backend is asked, the answer is validated against the response model and stored. A
    transient failure, a reply that is not a completion, or an answer outside the schema is
    repeated up to `max_attempts` times in all, `retry_delay` seconds apart. An answer that was
    paid for but is outside the schema is stored as unusable, so the budget keeps counting it.

    A reply that reached the server but is unusable is charged what the backend says it cost
    and stored as unusable, like an answer outside the schema. A refusal of the input
    (`JudgeRejectedError`) is not repeated; for a local judge it costs nothing and is not stored,
    so a rerun asks again. A reply cut off at the token limit of a request at temperature 0 is
    stored as unusable and not repeated (`JudgeTruncatedError`), since greedy decoding would cut
    it off again.
    Exhausted attempts are not stored either; the readiness check runs again before the
    next call, so a judge that went away stops the run instead of failing every later message in
    turn. Transient failures are counted in `usage`. A backend of a paid API reports what a
    failed or refused call may have cost, and the client charges it and stores a line that
    `get` never serves (`CallOutcome.UNKNOWN_COST`) before it repeats or raises, so every call
    that may have been billed reaches the ledger. A reply that stops the run
    (`JudgeStopRunError`) is charged, stored as unusable and then raised, not repeated.

    The backend is checked for readiness once, before the first call it has to make, so a run
    served entirely by the cache needs no judge. A failed call raises, and the calls stored so
    far stay in the cache, so a rerun continues where this one stopped.

    `ask` may be called from several threads at once, for different requests: the cache, the
    budget, the readiness check and the counters are used under one lock, and only the backend
    call, which is the slow part, runs outside it. The budget is checked before each call, so
    with `n` calls in flight it can end above its limit by at most `n` calls' cost.
    """

    def __init__(
        self,
        backend: JudgeBackend,
        cache: CallCache,
        budget: Budget,
        settings: JudgeRetrySettings,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Take the backend, the cache, the budget, the retry settings and the sleep function."""
        self._backend = backend
        self._cache = cache
        self._budget = budget
        self._settings = settings
        self._sleep = sleep
        self._ready = False
        self._transient_failures = 0
        self._lock = threading.Lock()

    @property
    def usage(self) -> JudgeUsage:
        """What the budget holds and what this run added, plus the transient failures so far."""
        return JudgeUsage(
            cache_calls_total=self._budget.spent,
            calls_this_run=self._budget.spent_this_run,
            transient_failures=self._transient_failures,
        )

    def ask[ResponseT: BaseModel](
        self, request: JudgeRequest, response_model: type[ResponseT]
    ) -> JudgeAnswer[ResponseT]:
        """Answer `request` from the cache or the backend, as a validated `response_model`.

        Raises:
            BudgetExceededError: The budget is spent before a needed call.
            CallCacheError: The stored answer does not fit `response_model`, which means the
                prompt version was not bumped after the schema changed.
            JudgeUnavailableError: The backend is not ready.
            JudgeRejectedError: The judge refused this input.
            JudgeAttemptsExhaustedError: Every attempt failed.
        """
        key = request.cache_key()
        with self._lock:
            stored = self._cache.get(key)
        if stored is not None:
            parsed = self._parse_stored(stored, response_model)
            return JudgeAnswer(
                parsed,
                from_cache=True,
                token_logprobs=stored.token_logprobs,
                prompt_tokens=stored.prompt_tokens,
                cached_prompt_tokens=stored.cached_prompt_tokens,
            )
        call, parsed = self._call(request, key, response_model)
        self._store(call)
        return JudgeAnswer(
            parsed,
            from_cache=False,
            token_logprobs=call.token_logprobs,
            prompt_tokens=call.prompt_tokens,
            cached_prompt_tokens=call.cached_prompt_tokens,
        )

    def _call[ResponseT: BaseModel](
        self, request: JudgeRequest, key: str, response_model: type[ResponseT]
    ) -> tuple[CachedCall, ResponseT]:
        last_failure: JudgeError | None = None
        for attempt in range(self._settings.max_attempts):
            if attempt:
                self._sleep(self._settings.retry_delay)
            self._reserve()
            try:
                completion = self._backend.complete(request)
            except JudgeTransientError as failure:
                self._note_transient_failure()
                self._keep_unknown_cost(request, key, failure.cost)
                last_failure = failure
                continue
            except JudgeRejectedError as failure:
                self._keep_unknown_cost(request, key, failure.cost)
                raise
            except JudgeResponseError as failure:
                self._keep_unusable(request, key, failure.cost)
                self._stop_if_a_repeat_is_pointless(request, key, failure)
                last_failure = failure
                continue
            self._charge(completion.cost)
            try:
                json.loads(completion.content, object_pairs_hook=_reject_repeated_keys)
                parsed = response_model.model_validate_json(completion.content)
            except (ValueError, ValidationError, RecursionError):
                self._keep_unusable(request, key, completion.cost, charged=True)
                last_failure = JudgeResponseError("the answer does not fit the schema")
                continue
            canonical = completion.model_copy(update={"content": parsed.model_dump_json()})
            return self._stored(request, key, canonical, CallOutcome.ANSWERED), parsed
        self._forget_readiness()
        message = (
            f"judge call failed after {self._settings.max_attempts} attempts; "
            f"last failure: {type(last_failure).__name__}: {last_failure}"
        )
        raise JudgeAttemptsExhaustedError(message) from last_failure

    @staticmethod
    def _stop_if_a_repeat_is_pointless(
        request: JudgeRequest, key: str, failure: JudgeResponseError
    ) -> None:
        if isinstance(failure, JudgeStopRunError):
            raise failure
        if isinstance(failure, JudgeReplyTruncatedError) and not request.temperature:
            logger.warning(
                "request %s: reply stopped at its token limit, not repeated at temperature 0",
                key[:KEY_ID_LENGTH],
            )
            message = "judge reply stopped at its token limit; a repeat would too"
            raise JudgeTruncatedError(message) from failure

    def _keep_unusable(
        self, request: JudgeRequest, key: str, cost: float, *, charged: bool = False
    ) -> None:
        if not charged:
            self._charge(cost)
        unusable = JudgeCompletion(
            content=UNUSABLE_CONTENT, prompt_tokens=0, completion_tokens=0, cost=cost, seconds=0.0
        )
        self._store(self._stored(request, key, unusable, CallOutcome.MALFORMED))

    def _keep_unknown_cost(self, request: JudgeRequest, key: str, cost: float) -> None:
        if not cost:
            return
        self._charge(cost)
        unknown = JudgeCompletion(
            content=UNUSABLE_CONTENT, prompt_tokens=0, completion_tokens=0, cost=cost, seconds=0.0
        )
        self._store(self._stored(request, key, unknown, CallOutcome.UNKNOWN_COST))

    def _reserve(self) -> None:
        with self._lock:
            self._budget.ensure_room()
            if not self._ready:
                self._backend.ensure_ready()
                self._ready = True

    def _charge(self, cost: float) -> None:
        with self._lock:
            self._budget.charge(cost)

    def _store(self, call: CachedCall) -> None:
        with self._lock:
            self._cache.put(call)

    def _note_transient_failure(self) -> None:
        with self._lock:
            self._transient_failures += 1

    def _forget_readiness(self) -> None:
        with self._lock:
            self._ready = False

    @staticmethod
    def _stored(
        request: JudgeRequest, key: str, completion: JudgeCompletion, outcome: CallOutcome
    ) -> CachedCall:
        return CachedCall(
            **completion.model_dump(),
            outcome=outcome,
            key=key,
            model=request.model,
            revision=request.revision,
            prompt_version=request.prompt_version,
        )

    @staticmethod
    def _parse_stored[ResponseT: BaseModel](
        stored: CachedCall, response_model: type[ResponseT]
    ) -> ResponseT:
        try:
            return response_model.model_validate_json(stored.content)
        except ValidationError:
            message = (
                f"stored answer {stored.key[:12]} does not fit {response_model.__name__}: "
                "bump the prompt version after changing the schema"
            )
            raise CallCacheError(message) from None
