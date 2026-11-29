"""Records of a judge call: the request, the completion, and the cache entry (D24)."""

import hashlib
import json
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class JudgeRequest(BaseModel):
    """One judge call: who is asked, what, and the schema the answer must fit.

    `revision` and `prompt_version` are not sent to the server; they identify what produced an
    answer, so the cache key changes when the model's commit or the prompt template changes.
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

    def cache_key(self) -> str:
        """SHA-256 of every field, in a canonical JSON form that does not depend on key order."""
        canonical = json.dumps(
            self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class CallOutcome(StrEnum):
    """What a stored call was: an answer, or an unusable reply that was paid for.

    An unusable reply is never served; it is kept, with its content blanked, so the budget
    counts it. A refusal of the input costs nothing and is not stored: a rerun asks again.
    """

    ANSWERED = "answered"
    MALFORMED = "malformed"


class JudgeCompletion(BaseModel):
    """What a backend returns: the raw answer text, token counts, cost and wall time.

    `cost` is in the unit of the budget: calls for the local judge, dollars for a paid API.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    content: str
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    cost: float = Field(ge=0, allow_inf_nan=False)
    seconds: float = Field(ge=0, allow_inf_nan=False)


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
