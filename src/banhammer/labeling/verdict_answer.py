"""The answer of the Stage-1 judge: rule ids, verdict, severity, confidence and discretion (D7)."""

from collections import Counter
from collections.abc import Collection
from typing import Annotated, ClassVar, Self

from pydantic import BaseModel, ConfigDict, Field, WithJsonSchema, field_validator, model_validator

from banhammer.core.constants import SEVERITY_MAX, SEVERITY_MIN, Verdict
from banhammer.labeling.constants import (
    CONFIDENCE_MAX,
    CONFIDENCE_MIN,
    MAX_CITED_RULES,
)

VerdictField = Annotated[
    Verdict, WithJsonSchema({"type": "string", "enum": [member.value for member in Verdict]})
]


class VerdictAnswer(BaseModel):
    """What the judge says about one pair: the rules cited, the verdict and how sure it is.

    The fields are in the order the judge writes them: the rules first, since the primary rule
    decides the verdict and the severity. `rule_ids` are ranked, the primary rule first, without
    repeats; V0 cites none and every other verdict cites at least one. Only the pairs of the grid
    of D7 are valid. A model made by `verdict_answer_model` also refuses ids outside one ruleset.
    Strict mode accepts exact types only, so `"1"` is not a severity.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    known_rule_ids: ClassVar[frozenset[str] | None] = None

    rule_ids: tuple[str, ...] = Field(max_length=MAX_CITED_RULES)
    verdict: VerdictField
    severity: int = Field(ge=SEVERITY_MIN, le=SEVERITY_MAX)
    confidence: float = Field(ge=CONFIDENCE_MIN, le=CONFIDENCE_MAX, allow_inf_nan=False)
    discretion_used: bool

    @field_validator("rule_ids")
    @classmethod
    def _rule_ids_are_distinct_and_in_the_ruleset(
        cls, rule_ids: tuple[str, ...]
    ) -> tuple[str, ...]:
        repeated = sorted(rule_id for rule_id, count in Counter(rule_ids).items() if count > 1)
        if repeated:
            message = f"{len(repeated)} rule id(s) are cited more than once"
            raise ValueError(message)
        if cls.known_rule_ids is not None:
            unknown = [rule_id for rule_id in rule_ids if rule_id not in cls.known_rule_ids]
            if unknown:
                message = f"{len(unknown)} cited rule id(s) are not in the ruleset"
                raise ValueError(message)
        return rule_ids

    @model_validator(mode="after")
    def _verdict_severity_and_citations_agree(self) -> Self:
        if not self.verdict.admits(self.severity):
            message = f"severity {self.severity} is not valid for {self.verdict.value}"
            raise ValueError(message)
        if bool(self.rule_ids) != (self.verdict is not Verdict.V0):
            message = "V0 cites no rule and every other verdict cites at least one"
            raise ValueError(message)
        return self


def verdict_answer_model(rule_ids: Collection[str]) -> type[VerdictAnswer]:
    """The answer model of one ruleset: `VerdictAnswer` that also refuses any other rule id.

    The judge client validates every reply against the model it is given, so an id outside the
    ruleset makes the reply unusable and it is handled as any other malformed reply.
    """
    known = frozenset(rule_ids)

    class RulesetVerdictAnswer(VerdictAnswer):
        """`VerdictAnswer` bound to the rule ids of one ruleset."""

        known_rule_ids: ClassVar[frozenset[str] | None] = known

    return RulesetVerdictAnswer
