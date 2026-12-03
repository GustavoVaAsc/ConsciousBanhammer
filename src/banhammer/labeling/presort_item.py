"""The queue item of the presort: a review item with the judge's answers beside it."""

from typing import Self

from pydantic import Field

from banhammer.labeling.constants import Combination, RulePairLabel
from banhammer.labeling.rule_pair_scorer import PairJudgement
from banhammer.rules import EntailmentReviewItem


class PresortedItem(EntailmentReviewItem):
    """An entailment review item with the judge's score and its answer in each order.

    `p_same` is the score the queue is sorted by (`presort.combination` of the two orders).
    `p_same_ab` and `verdict_ab` are the answer with `rule_a` shown first, `p_same_ba` and
    `verdict_ba` the answer with `rule_b` first. A verdict names how the second rule shown stands
    to the first: `narrower` in one order should be `broader` in the other, and two orders that
    disagree on `same` are the pairs to read first. A low score is an annotation, never a
    decision. All five are null for a pair the judge could not answer (it refused the pair or
    every attempt failed); such a pair is sorted last, and the reviewer reads it like any other.
    """

    p_same: float | None = Field(ge=0, le=1)
    p_same_ab: float | None = Field(ge=0, le=1)
    p_same_ba: float | None = Field(ge=0, le=1)
    verdict_ab: RulePairLabel | None
    verdict_ba: RulePairLabel | None

    @classmethod
    def of(
        cls,
        item: EntailmentReviewItem,
        judgement: PairJudgement | None,
        combination: Combination,
    ) -> Self:
        """The item with the judge's `judgement` of its pair, or all nulls when it has none."""
        if judgement is None:
            return cls(
                **item.model_dump(),
                p_same=None,
                p_same_ab=None,
                p_same_ba=None,
                verdict_ab=None,
                verdict_ba=None,
            )
        return cls(
            **item.model_dump(),
            p_same=judgement.p_same(combination),
            p_same_ab=judgement.forward.p_same,
            p_same_ba=judgement.backward.p_same,
            verdict_ab=judgement.forward.verdict,
            verdict_ba=judgement.backward.verdict,
        )
