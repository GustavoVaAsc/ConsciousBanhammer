"""Why a hosted Step-B call left a pair unanswered.

Functional module: one stateless mapping from an exception to a reason, shared by the Step-B
comparison and the hosted labelling.
"""

from banhammer.labeling.errors import (
    JudgeRejectedError,
    JudgeTruncatedError,
    VerdictCitationError,
    VerdictLogprobError,
)
from banhammer.labeling.stepb_records import StepBFailure


def failure_of(failure: Exception) -> StepBFailure:
    """The reason a pair is left unanswered after `failure`; any other judge failure is `FAILED`."""
    if isinstance(failure, JudgeRejectedError):
        return StepBFailure.REFUSED
    if isinstance(failure, JudgeTruncatedError):
        return StepBFailure.TRUNCATED
    if isinstance(failure, VerdictLogprobError):
        return StepBFailure.LOGPROB_ERROR
    if isinstance(failure, VerdictCitationError):
        return StepBFailure.CITATION_ERROR
    return StepBFailure.FAILED
