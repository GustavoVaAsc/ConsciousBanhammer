"""Plain records the models take in: texts of a message and a rule item, labels, encoded input.

They are independent of the pairs schema of `pairing`: whoever reads the pairs builds them.
"""

from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from banhammer.core.constants import SEVERITY_MAX, SEVERITY_MIN, Verdict

Severity = Annotated[int, Field(ge=SEVERITY_MIN, le=SEVERITY_MAX)]


class ModelsRecord(BaseModel):
    """Base of the records of this subpackage: frozen, no unknown fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class RuleItem(ModelsRecord):
    """The text of one rule item, with the scope and exceptions it states, if any."""

    text: str = Field(min_length=1)
    scope: str | None = Field(default=None, min_length=1)
    exceptions: str | None = Field(default=None, min_length=1)


class MessageText(ModelsRecord):
    """The target message and its parent, `None` when the message has none (D16)."""

    text: str = Field(min_length=1)
    parent: str | None = Field(default=None, min_length=1)


class MessageLabels(ModelsRecord):
    """The labels of one message: a violation flag and a severity per item, and the verdict.

    `weight` is the weight of the message in the loss: 1 for a plain sample, the inverse of the
    inclusion probability for an importance-weighted one.
    """

    violations: tuple[bool, ...] = Field(min_length=1)
    severities: tuple[Severity, ...] = Field(min_length=1)
    verdict: Verdict
    weight: float = Field(default=1.0, gt=0)

    @property
    def primary_severity(self) -> int:
        """The severity of the message's primary rule: the violated item with the highest severity.

        It is 0 when no item is violated. This is the severity target of the flat baseline, which
        sees no rule.
        """
        return max(
            (
                severity
                for violated, severity in zip(self.violations, self.severities, strict=True)
                if violated
            ),
            default=SEVERITY_MIN,
        )

    def for_flat_baseline(self) -> "MessageLabels":
        """The message as one input: any item violated, the primary severity, the same verdict."""
        return MessageLabels(
            violations=(any(self.violations),),
            severities=(self.primary_severity,),
            verdict=self.verdict,
            weight=self.weight,
        )

    @model_validator(mode="after")
    def _one_label_per_item(self) -> Self:
        if len(self.violations) != len(self.severities):
            message = (
                f"{len(self.violations)} violation flags but {len(self.severities)} severities"
            )
            raise ValueError(message)
        return self


class EncodedMessage(ModelsRecord):
    """The token ids of every (message, item) input of one message, and its labels if known."""

    item_ids: tuple[tuple[int, ...], ...] = Field(min_length=1)
    labels: MessageLabels | None = None

    @model_validator(mode="after")
    def _labels_cover_the_items(self) -> Self:
        if self.labels is not None and len(self.labels.violations) != len(self.item_ids):
            message = f"{len(self.labels.violations)} labels for {len(self.item_ids)} items"
            raise ValueError(message)
        return self
