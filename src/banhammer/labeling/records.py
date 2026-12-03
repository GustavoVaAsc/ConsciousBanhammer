"""Records of a judge call: the request, the completion, and the cache entry (D24)."""

import hashlib
import json
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from banhammer.labeling.constants import MAX_TOP_LOGPROBS


class JudgeRequest(BaseModel):
    """One judge call: who is asked, what, and the schema the answer must fit.

    `revision` and `prompt_version` are not sent to the server; they identify what produced an
    answer, so the cache key changes when the model's commit or the prompt template changes.
    `top_logprobs` is how many alternatives per generated token the server returns with the
    answer; 0 asks for no logprobs at all.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str
    revision: str
    prompt_version: str
    system: str
    user: str
    response_schema: dict[str, object]
    temperature: float
    max_tokens: int
    top_logprobs: int = Field(default=0, ge=0, le=MAX_TOP_LOGPROBS)

    def cache_key(self) -> str:
        """SHA-256 of every field, in a canonical JSON form that does not depend on key order.

        A field at its default is left out, so adding a field with a default does not change the
        key of a request that does not use it, and the answers already stored stay reachable.
        """
        canonical = json.dumps(
            self.model_dump(mode="json", exclude_defaults=True),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class CallOutcome(StrEnum):
    """What a stored call was: an answer, or an unusable reply that was paid for.

    An unusable reply is never served; it is kept, with its content blanked, so the budget
    counts it. A refusal of the input costs nothing and is not stored: a rerun asks again.
    """

    ANSWERED = "answered"
    MALFORMED = "malformed"


class TokenAlternative(BaseModel):
    """One candidate token at a position of the answer, with its log-probability (at most 0)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    token: str
    logprob: float = Field(le=0, allow_inf_nan=False)


class GeneratedToken(BaseModel):
    """A token of the answer, its log-probability and the `top` alternatives at its position.

    The tokens of an answer, joined, are its raw text. Only the generated answer is here, never
    the prompt, so no message text is stored.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    token: str
    logprob: float = Field(le=0, allow_inf_nan=False)
    top: tuple[TokenAlternative, ...]


class JudgeCompletion(BaseModel):
    """What a backend returns: the raw answer text, token counts, cost and wall time.

    `cost` is in the unit of the budget: calls for the local judge, dollars for a paid API.
    `token_logprobs` holds the generated tokens with their alternatives when the request asked
    for them (`JudgeRequest.top_logprobs`), and is empty otherwise.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    content: str
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    cost: float = Field(ge=0, allow_inf_nan=False)
    seconds: float = Field(ge=0, allow_inf_nan=False)
    token_logprobs: tuple[GeneratedToken, ...] = ()


class CachedCall(JudgeCompletion):
    """A completion stored under the key of its request, with what identifies the request.

    The prompt and the message are not stored, only the key, so the cache holds no message text.
    The key is an unsalted hash of the prompt, so anyone holding the file can test a guessed
    message against it; the file is private data (H14).
    """

    outcome: CallOutcome
    key: str
    model: str
    revision: str
    prompt_version: str
