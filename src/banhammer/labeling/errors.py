"""Exceptions of the labeling subpackage; their messages never carry message text (H12)."""

from banhammer.core.errors import BanhammerError


class LabelingError(BanhammerError):
    """Base class of the exceptions of the labeling subpackage."""


class JudgeError(LabelingError):
    """Base class of the failures of a judge call."""


class JudgeUnavailableError(JudgeError):
    """The judge cannot take calls: not reachable, not healthy, or it refuses the key or model."""


class CacheMissError(JudgeUnavailableError):
    """A call that must be served by the call cache is not in it, and no judge is asked instead."""


class JudgeTransientError(JudgeError):
    """A judge call failed in a way a repeat may fix: a timeout, a lost connection, a 5xx.

    `cost` is what the failed call may have cost: 0 for a local judge, and for a paid API the
    most one call may cost, because a call that failed on the way back may still be billed.
    `rate_limited` is true for a 429, and `retry_after` is the seconds the server asked to wait
    (its `Retry-After` header) or None.
    """

    def __init__(
        self,
        message: str,
        cost: float = 0.0,
        *,
        rate_limited: bool = False,
        retry_after: float | None = None,
    ) -> None:
        """Take the message, the possible cost of the failed call and what the server said."""
        super().__init__(message)
        self.cost = cost
        self.rate_limited = rate_limited
        self.retry_after = retry_after


class JudgeResponseError(JudgeError):
    """A judge answered with a body that is not the schema-valid answer that was asked for.

    `cost` is what the reply cost although it is unusable: the call reached the server, so a
    budget must still count it. `provider` is the name of the provider the reply says served
    it, or None when the reply names none or is not a chat completion at all.
    """

    def __init__(self, message: str, cost: float = 0.0, provider: str | None = None) -> None:
        """Take the message, the cost of the unusable reply and the provider it names."""
        super().__init__(message)
        self.cost = cost
        self.provider = provider


class JudgeReplyTruncatedError(JudgeResponseError):
    """A judge reply stopped at the token limit of the request, so its answer is cut off."""


class JudgeStopRunError(JudgeResponseError):
    """A reply that was paid for and after which the run must not go on.

    Its cost is unknown or above the most one call may cost, or it came from another provider
    than the one pinned: the dollar stop cannot be trusted past it. The client records the call
    at `cost` and stops the run with this error.
    """


class JudgeRejectedError(JudgeError):
    """The judge refused this input (400, 413 or 422), which a repeat cannot fix.

    `cost` is what the refused call may have cost, as for `JudgeTransientError`.
    """

    def __init__(self, message: str, cost: float = 0.0) -> None:
        """Take the message and the possible cost of the refused call."""
        super().__init__(message)
        self.cost = cost


class JudgeAttemptsExhaustedError(JudgeError):
    """Every attempt of a call failed."""


class JudgeTruncatedError(JudgeAttemptsExhaustedError):
    """A reply at temperature 0 stopped at its token limit, so no repeat was made.

    The judge decodes greedily, so the same request would be cut off at the same place; the call
    is counted as failed after its first attempt.
    """


class BudgetExceededError(LabelingError):
    """The budget of the judge is spent, so no further call is made (D24)."""


class InvalidBudgetError(LabelingError):
    """A budget was given a limit or an amount that is negative or not a finite number."""


class InvalidShareError(LabelingError):
    """Too many candidates were left unanswered, so the flags are not trustworthy."""


class InvalidStreakError(LabelingError):
    """Too many candidates in a row were left unanswered, so the judge is probably unusable."""


class StepAIncompleteError(LabelingError):
    """Pairs have no readable Step-A answer, in the call cache or in the Stage-1 labels."""


class HostedCandidateError(LabelingError):
    """A model named for the hosted labelling is not one of the candidates of `stepb_bakeoff`."""


class HostedLabellingNotApprovedError(LabelingError):
    """The owner has not switched on the sending of pairs to OpenRouter for the hosted labelling."""


class SyntheticExampleError(LabelingError):
    """The synthetic examples file or its examples are invalid; messages give counts, never text."""


class LedgerMissingError(LabelingError):
    """The dollar ledger does not exist, so a run would start the spending cap again from zero."""


class LedgerExistsError(LabelingError):
    """A new dollar ledger was asked for, but one exists, so its spending would be forgotten."""


class Stage1HitsError(LabelingError):
    """The Stage-1 labels were made with another prompt or judge than the one this run builds."""


class CallCacheError(LabelingError):
    """The call cache file holds a line or an entry that cannot be read."""


class CallCacheMissingError(CallCacheError):
    """The call cache, or its directory, does not exist and it was opened without creating it."""


class CommandInputError(LabelingError):
    """The frame given to the command filter lacks a column it needs."""


class CommandFlagsError(LabelingError):
    """The command flags file does not hold the flags schema, or lists a message twice."""


class CommandTextsError(LabelingError):
    """The stripped command texts file does not hold the texts schema, or lists a message twice."""


class VerdictLogprobError(LabelingError):
    """An answer carries no log-probability for any label, so its probabilities are unknown."""


class VerdictCitationError(LabelingError):
    """A verdict cites a rule that the hit detector did not flag, so it is not a usable answer."""


class UnscoredShareError(LabelingError):
    """Too many pairs were left unscored, so the presort is not trustworthy."""


class VerdictExamplesError(LabelingError):
    """The few-shot examples file is missing, unreadable or does not hold what the prompt needs."""


class VerdictPromptError(LabelingError):
    """A pair names a ruleset the prompt was not built for."""


class DevDrawError(LabelingError):
    """The owner's dev draw is missing where it is required, or its files disagree."""


class PilotDirectoryError(LabelingError):
    """The directory of the pilot export is a symbolic link or has one among its components."""


class Stage1InputError(LabelingError):
    """The pairs, the messages or the rules given to a Stage-1 step do not fit together."""


class HitBakeoffInputError(LabelingError):
    """The dev draw, the owner's labels and the pairs given to the bake-off do not fit together."""


class WorkSkippedError(LabelingError):
    """An item of a concurrent run was never started because an earlier one failed."""
