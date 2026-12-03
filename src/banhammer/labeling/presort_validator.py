"""Validation of the presort score on the reviewer's earlier decisions."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from banhammer.labeling.constants import Combination
from banhammer.labeling.presort_metrics import PopulationMetrics, RankingQuality, ThresholdOutcome
from banhammer.labeling.ranking_metrics import (
    average_precision,
    recall_at_or_above,
    roc_auc,
    share_below,
)
from banhammer.labeling.rule_pair_scorer import PairJudgement


class ScoredDecision(BaseModel):
    """An earlier decision of the reviewer with the judge's answer for its pair.

    `baselines` are the scores the earlier stage gave the pair, by name, when it is still a
    candidate pair; empty otherwise.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule_a: str
    rule_b: str
    accept: bool
    judgement: PairJudgement
    baselines: dict[str, float]


class PresortValidator:
    """Measures how well the presort score ranks accepted pairs first, and what a cut would cost.

    Rejecting below a threshold is only ever reported here, never done: the owner reads the
    recall of accepted pairs against the share of the queue removed and decides.
    """

    def __init__(self, combination: Combination, thresholds: Sequence[float]) -> None:
        """Take the combination the queue is sorted by and the thresholds to report."""
        self._combination = combination
        self._thresholds = tuple(thresholds)

    def validate(
        self, decisions: Sequence[ScoredDecision], queue_scores: Sequence[float]
    ) -> PopulationMetrics:
        """The ranking quality and the threshold outcomes on `decisions`.

        `queue_scores` are the scores of the pairs in the queue, for the share of it that a
        threshold would remove.
        """
        accepted = np.array([decision.accept for decision in decisions], dtype=np.bool_)
        scores = self._scores(decisions, self._combination)
        queue = np.array(queue_scores, dtype=np.float64)
        return PopulationMetrics(
            pairs=len(decisions),
            accepted=int(accepted.sum()),
            rankings=self._rankings(decisions, accepted),
            thresholds=tuple(
                self._outcome(threshold, scores, accepted, queue) for threshold in self._thresholds
            ),
        )

    @staticmethod
    def _scores(
        decisions: Sequence[ScoredDecision], combination: Combination
    ) -> NDArray[np.float64]:
        return np.array(
            [decision.judgement.p_same(combination) for decision in decisions], dtype=np.float64
        )

    def _rankings(
        self, decisions: Sequence[ScoredDecision], accepted: NDArray[np.bool_]
    ) -> dict[str, RankingQuality]:
        named = {
            f"p_same_{combination.value}": self._scores(decisions, combination)
            for combination in Combination
        }
        shared = (
            set(decisions[0].baselines).intersection(*(d.baselines for d in decisions[1:]))
            if decisions
            else set()
        )
        named |= {
            name: np.array([decision.baselines[name] for decision in decisions], dtype=np.float64)
            for name in sorted(shared)
        }
        return {
            name: RankingQuality(
                roc_auc=roc_auc(scores, accepted),
                average_precision=average_precision(scores, accepted),
            )
            for name, scores in named.items()
        }

    @staticmethod
    def _outcome(
        threshold: float,
        scores: NDArray[np.float64],
        accepted: NDArray[np.bool_],
        queue: NDArray[np.float64],
    ) -> ThresholdOutcome:
        return ThresholdOutcome(
            threshold=threshold,
            accepted_lost=int((accepted & (scores < threshold)).sum()),
            recall_of_accepted=recall_at_or_above(scores, accepted, threshold),
            decided_removed_share=share_below(scores, threshold),
            queue_removed_share=share_below(queue, threshold),
        )
