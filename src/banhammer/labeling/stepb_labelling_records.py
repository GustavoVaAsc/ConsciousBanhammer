"""The records of the hosted Step-B labelling: a label per pair, the spot-check queue, the metrics.

Pair ids, rule ids, labels and numbers only, never a message text (H12, H14).
"""

from pydantic import Field

from banhammer.core.constants import Verdict
from banhammer.labeling.constants import SpotCheckGroup
from banhammer.labeling.settings import HostedModelSettings
from banhammer.labeling.stepb_records import StepBFailure, StepBPromptCache, StepBRecord


class PairLabel(StepBRecord):
    """The label of one pair: the lead model's, the second model's and whether they agree.

    `verdict`, `severity` and `rule_ids` are the final label and are the lead model's. They are
    null when the lead model refused or failed the pair (`lead_failure` says why), so a pair
    without a label is never a pass; only a pair with no hit rule (`hit_rule_ids` empty) is V0,
    and it needed no call. `second_*` are the second model's answer or, null together, its
    `second_failure`. `agree` is true when both models gave the same verdict (whatever the
    severity and the rule), false when they gave different ones, and null when either has none.
    """

    pair_id: str
    hit_rule_ids: tuple[str, ...]
    verdict: Verdict | None
    severity: int | None
    rule_ids: tuple[str, ...] | None
    lead_failure: StepBFailure | None
    second_verdict: Verdict | None
    second_severity: int | None
    second_rule_ids: tuple[str, ...] | None
    second_failure: StepBFailure | None
    agree: bool | None

    @property
    def verdict_gap(self) -> int | None:
        """How many steps apart the two verdicts are on the scale, or None if either is missing."""
        if self.verdict is None or self.second_verdict is None:
            return None
        return abs(self.verdict.ordinal - self.second_verdict.ordinal)

    @property
    def fully_agree(self) -> bool | None:
        """Whether verdict, severity and cited rules are all equal, or None if either is missing."""
        if self.agree is None:
            return None
        return (
            self.agree
            and self.severity == self.second_severity
            and self.rule_ids == self.second_rule_ids
        )

    @property
    def rule_gap(self) -> int | None:
        """How many rules only one of the two models cites, or None if either is missing."""
        if self.rule_ids is None or self.second_rule_ids is None:
            return None
        return len(set(self.rule_ids) ^ set(self.second_rule_ids))

    @property
    def severity_gap(self) -> int | None:
        """How far apart the two severities are, or None if either is missing."""
        if self.severity is None or self.second_severity is None:
            return None
        return abs(self.severity - self.second_severity)


class SpotCheckItem(StepBRecord):
    """One pair of the owner's spot-check queue: its id, its group and its place in the queue.

    `rank` starts at 1; the groups follow the order of `SpotCheckGroup`.
    """

    pair_id: str
    group: SpotCheckGroup
    rank: int = Field(ge=1)


class ModelRun(StepBRecord):
    """What one model did over the pairs it was asked about (the pairs with a hit).

    `verdicts` counts its answers by verdict, `unanswered` the pairs it refused or failed by
    reason. `answers_from_cache` and `answers_from_judge` say where its answers came from, and
    `prompt_cache` whether the provider's prompt cache hit over them.
    """

    verdicts: dict[Verdict, int]
    unanswered: dict[StepBFailure, int]
    answers_from_cache: int
    answers_from_judge: int
    transient_failures: int
    prompt_cache: StepBPromptCache


class AgreementCounts(StepBRecord):
    """How often the two models gave the same verdict, over the pairs both answered.

    `agreement_rate` is null when no pair was answered by both. `fully_agreed_pairs` are those
    that also gave the same severity and the same cited rules, and `full_agreement_rate` their
    share. `disagreements_by_gap` counts the pairs they disagreed on by how many steps apart the
    two verdicts are on the scale, 1 to 3.
    """

    compared_pairs: int
    agreed_pairs: int
    agreement_rate: float | None
    fully_agreed_pairs: int
    full_agreement_rate: float | None
    disagreements_by_gap: dict[int, int]


class StepBLabellingProvenance(StepBRecord):
    """What a run was made with: the two hosted models, Step A, the prompt and the scope.

    `lead` and `second` are the pins of the two models, as in `stepb_bakeoff.candidates`.
    `step_a_model` and `step_a_revision` are the local judge whose Stage-1 hits are used.
    `pair_limit` is null for a full run and N for a smoke test of N pairs with a hit.
    """

    lead: HostedModelSettings
    second: HostedModelSettings
    step_a_model: str
    step_a_revision: str
    prompt_version: str
    prompt_hash: str
    examples_are_placeholders: bool
    pair_limit: int | None


class StepBLabellingReport(StepBLabellingProvenance):
    """The metrics of one run of the hosted labelling: counts, agreement, failures and dollars.

    `pool_pairs` are the unique pairs there are and `pairs` those this run labelled, fewer in a
    smoke test. `hit_pairs` are the pairs Step A flagged a rule for, which both models were asked
    about, and `no_hit_pairs` the passes that needed no call. `labelled_pairs` have a final
    label (the passes and the pairs the lead answered) and `unlabelled_pairs` do not, because
    the lead refused or failed them. `final_verdicts` counts the labelled pairs by verdict.
    `cost_usd_this_run` is what this run was charged for both models together and
    `cost_usd_total` what the shared ledger holds over every run and model. The last four counts
    are the queue: the pairs of each group of `SpotCheckGroup`.
    """

    pool_pairs: int
    pairs: int
    hit_pairs: int
    no_hit_pairs: int
    labelled_pairs: int
    unlabelled_pairs: int
    final_verdicts: dict[Verdict, int]
    lead_run: ModelRun
    second_run: ModelRun
    agreement: AgreementCounts
    cost_usd_this_run: float
    cost_usd_total: float
    spot_check_disagreements: int
    spot_check_detail_differs: int
    spot_check_unlabelled: int
    spot_check_agreed: int
