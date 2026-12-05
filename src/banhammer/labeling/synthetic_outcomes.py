"""What each model made of a synthetic example, and whether the panel keeps it."""

from dataclasses import dataclass

from banhammer.core.constants import Verdict
from banhammer.labeling.constants import DROP_PRECEDENCE, PanelOutcome
from banhammer.labeling.stepb_labelling_records import PairLabel
from banhammer.labeling.synthetic_records import SyntheticExample


@dataclass(frozen=True)
class CheckedExample:
    """A synthetic example, the panel's label of it and the outcome of each model.

    The example is kept only when both models agreed with it: each gave the example's verdict
    and cited its rule. The severity of either model is not compared and is never used.
    """

    example: SyntheticExample
    label: PairLabel
    lead: PanelOutcome
    second: PanelOutcome

    @property
    def kept(self) -> bool:
        """Whether both models gave the example's verdict and cited its rule."""
        return self.lead is PanelOutcome.AGREED and self.second is PanelOutcome.AGREED

    @property
    def drop_reason(self) -> PanelOutcome | None:
        """Why the example is dropped: the first of `DROP_PRECEDENCE` that applies to either model.

        None when the example is kept.
        """
        return next(
            (reason for reason in DROP_PRECEDENCE if reason in {self.lead, self.second}), None
        )


def check_example(example: SyntheticExample, label: PairLabel) -> CheckedExample:
    """The outcome of each model on `example`, from the panel's `label` of it."""
    return CheckedExample(
        example=example,
        label=label,
        lead=_outcome(example, label.verdict, label.rule_ids),
        second=_outcome(example, label.second_verdict, label.second_rule_ids),
    )


def _outcome(
    example: SyntheticExample, verdict: Verdict | None, rule_ids: tuple[str, ...] | None
) -> PanelOutcome:
    if verdict is None or rule_ids is None:
        return PanelOutcome.NO_ANSWER
    if verdict is not example.target_verdict:
        return PanelOutcome.VERDICT_MISMATCH
    if example.rule_id not in rule_ids:
        return PanelOutcome.RULE_MISMATCH
    return PanelOutcome.AGREED
