"""The `JudgeBackend` protocol: the one seam between the judge client and a judge (D6, D24)."""

from typing import Protocol

from banhammer.labeling.records import JudgeCompletion, JudgeRequest


class JudgeBackend(Protocol):
    """A judge that answers structured requests: the local vLLM now, paid APIs at Stage 2."""

    def ensure_ready(self) -> None:
        """Return when the judge can take calls.

        Raises:
            JudgeUnavailableError: The judge cannot take calls, with the reason.
        """
        ...

    def complete(self, request: JudgeRequest) -> JudgeCompletion:
        """Send `request` once and return the raw answer.

        Raises:
            JudgeTransientError: The call failed in a way a repeat may fix.
            JudgeRejectedError: The judge refused this input; other inputs may still work.
            JudgeUnavailableError: The judge refused the call itself (key, model name).
            JudgeResponseError: The reply is not a completion; its `cost` says what it cost.
        """
        ...
