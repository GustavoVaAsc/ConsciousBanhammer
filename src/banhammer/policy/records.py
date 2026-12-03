"""Records the policy engine takes and returns."""

from datetime import timedelta
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from banhammer.core.constants import Verdict
from banhammer.core.sanctions import Sanction
from banhammer.policy.constants import Action, Basis
from banhammer.policy.errors import InvalidDecisionError, InvalidGridPairError
from banhammer.rules import RuleRecord


class PolicyRecord(BaseModel):
    """Base of the records of this subpackage: frozen, no unknown keys."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class ViolationHistory(PolicyRecord):
    """The prior violations of one user that the engine counts.

    `prior_violations` is the number inside the time window, counted by the caller: the engine
    holds no state and reads no clock.
    """

    prior_violations: int = Field(ge=0)


class PolicyCase(PolicyRecord):
    """One message as the engine sees it: the classifier output and the history of its author.

    `rule` is the rule the classifier cites, with its discretion flag and sanction hint; a V0
    verdict may leave it out. The verdict and severity must form a pair of the D7 grid.

    Raises:
        InvalidGridPairError: The pair is not on the D7 grid.
    """

    verdict: Verdict
    severity: int
    rule: RuleRecord | None
    history: ViolationHistory

    @model_validator(mode="after")
    def _pair_is_on_the_d7_grid(self) -> Self:
        if not self.verdict.admits(self.severity):
            message = (
                f"verdict {self.verdict} admits severities "
                f"{sorted(self.verdict.valid_severities)}, not {self.severity} (D7)"
            )
            raise InvalidGridPairError(message)
        return self


class PolicyDecision(PolicyRecord):
    """The engine's answer: the action, how long when it is a timeout, and the branch that chose it.

    `duration` is set exactly when the action is a timeout, and is then longer than zero.

    Raises:
        InvalidDecisionError: The duration and the action do not fit.
    """

    action: Action
    basis: Basis
    duration: timedelta | None = None

    @classmethod
    def of_sanction(cls, sanction: Sanction, basis: Basis) -> Self:
        """The decision that applies `sanction`, a ladder cell or a hint."""
        return cls(action=Action(sanction.kind.value), duration=sanction.duration, basis=basis)

    @model_validator(mode="after")
    def _duration_belongs_to_timeouts(self) -> Self:
        if self.action is Action.TIMEOUT:
            if self.duration is None or self.duration <= timedelta(0):
                message = "a timeout decision needs a duration longer than zero"
                raise InvalidDecisionError(message)
        elif self.duration is not None:
            message = f"a {self.action} decision has no duration, got {self.duration}"
            raise InvalidDecisionError(message)
        return self
