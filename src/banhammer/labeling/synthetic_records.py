"""The records of the synthetic check: an example, a dropped id, and the report of a run.

An example holds message text and is private; the dropped ids and the report hold ids, rule ids
and numbers only (H12, H14).
"""

from pathlib import PurePosixPath
from typing import Self

from pydantic import Field, field_validator, model_validator

from banhammer.core.constants import EXAMPLE_ID_PATTERN, Language, Verdict
from banhammer.labeling.constants import PanelOutcome, ScreenReason
from banhammer.labeling.settings import HostedModelSettings
from banhammer.labeling.stepb_labelling_records import AgreementCounts, ModelRun
from banhammer.labeling.stepb_records import StepBRecord


class SyntheticExample(StepBRecord):
    """One synthetic example of the owner's file: a message that is meant to break one rule.

    `ruleset_file` is the ruleset file the rule belongs to, whose stem is the ruleset id.
    `target_verdict` and `target_severity` are the label the example is meant to have: a
    violation (never V0) on the valid grid of D7. `parent` is the message it replies to, or null.
    `rationale` says why the example breaks the rule, for the owner; it is never shown to a judge.
    `parent`, `message` and `rationale` are never blank.
    """

    example_id: str = Field(pattern=EXAMPLE_ID_PATTERN)
    ruleset_file: str = Field(min_length=1)
    rule_id: str = Field(min_length=1)
    target_verdict: Verdict
    target_severity: int
    language: Language
    parent: str | None = Field(min_length=1)
    message: str = Field(min_length=1)
    rationale: str = Field(min_length=1)

    @property
    def ruleset_id(self) -> str:
        """The id of the ruleset of the example: the stem of its ruleset file."""
        return PurePosixPath(self.ruleset_file).stem

    @field_validator("parent", "message", "rationale")
    @classmethod
    def _text_is_not_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            message = "a text must not be blank"
            raise ValueError(message)
        return value

    @model_validator(mode="after")
    def _the_label_is_a_violation_on_the_valid_grid(self) -> Self:
        if self.target_verdict is Verdict.V0:
            message = "a synthetic example is a violation, not V0"
            raise ValueError(message)
        if not self.target_verdict.admits(self.target_severity):
            message = (
                f"severity {self.target_severity} is not valid for {self.target_verdict.value}"
            )
            raise ValueError(message)
        return self


class DroppedExample(StepBRecord):
    """An example that is not kept: why it was never sent, or what each model made of it.

    An example the screen left out (`screened`) was never sent and has no outcomes; an example
    that was asked has the outcome of the lead and of the second model and no `screened`.
    """

    example_id: str
    screened: ScreenReason | None
    lead: PanelOutcome | None
    second: PanelOutcome | None

    @model_validator(mode="after")
    def _screened_or_asked(self) -> Self:
        asked = self.lead is not None and self.second is not None
        if (self.screened is None) != asked or (self.lead is None) != (self.second is None):
            message = "a dropped example is either screened out or has an outcome of each model"
            raise ValueError(message)
        return self


class GroupCounts(StepBRecord):
    """How many examples a group had, how many the panel kept, and why it dropped the rest.

    `screened_out` counts the examples never sent, by reason. `dropped_by_reason` counts each
    example that was asked and not kept once, under the first of `no_answer`, `verdict_mismatch`
    and `rule_mismatch` that applies to either model. `dropped` is both together.
    """

    examples: int
    kept: int
    dropped: int
    screened_out: dict[ScreenReason, int]
    dropped_by_reason: dict[PanelOutcome, int]


class SyntheticCheckProvenance(StepBRecord):
    """What a run was made with: the two hosted models, the prompt and the scope.

    `example_limit` is null for a full run and N for a smoke test of the first N examples of the
    file.
    """

    lead: HostedModelSettings
    second: HostedModelSettings
    prompt_version: str
    prompt_hash: str
    examples_are_placeholders: bool
    example_limit: int | None


class SyntheticCheckReport(SyntheticCheckProvenance):
    """The metrics of one run of the synthetic check: counts, agreement and dollars.

    `file_examples` are the examples in the file and `overall.examples` those of this run, fewer
    under an `example_limit`. `overall`, `by_language` and `by_verdict` (the example's target
    verdict) count the examples kept, screened out and dropped. `lead_outcomes` and
    `second_outcomes` count what each model made of every example it was asked about, so a
    model's own mismatches show even when the other model dropped the example.
    `agreement` is the agreement of the two models on the verdict over the examples both
    answered. `lead_run` and `second_run` are what each model did (answers, failures, cache).
    """

    file_examples: int
    overall: GroupCounts
    by_language: dict[str, GroupCounts]
    by_verdict: dict[str, GroupCounts]
    lead_outcomes: dict[PanelOutcome, int]
    second_outcomes: dict[PanelOutcome, int]
    agreement: AgreementCounts
    lead_run: ModelRun
    second_run: ModelRun
    cost_usd_this_run: float
    cost_usd_total: float
