import pytest

from banhammer.labeling import (
    Combination,
    OrderJudgement,
    PairJudgement,
    PresortValidator,
    RulePairLabel,
    ScoredDecision,
)


def decision(accept: bool, forward: float, backward: float, **baselines: float) -> ScoredDecision:
    return ScoredDecision(
        rule_a="a-1",
        rule_b="b-1",
        accept=accept,
        judgement=PairJudgement(
            forward=OrderJudgement(verdict=RulePairLabel.SAME, p_same=forward),
            backward=OrderJudgement(verdict=RulePairLabel.SAME, p_same=backward),
        ),
        baselines=baselines,
    )


DECISIONS = [
    decision(True, 0.9, 0.8),
    decision(True, 0.6, 0.02),
    decision(False, 0.3, 0.2),
    decision(False, 0.04, 0.5),
]


def test_the_ranking_is_reported_for_both_combinations() -> None:
    metrics = PresortValidator(Combination.MIN, [0.5]).validate(DECISIONS, [0.9])
    assert (metrics.pairs, metrics.accepted) == (4, 2)
    assert set(metrics.rankings) == {"p_same_min", "p_same_mean"}
    assert metrics.rankings["p_same_min"].roc_auc == 0.5
    assert metrics.rankings["p_same_mean"].roc_auc == 1.0


def test_a_threshold_reports_the_accepted_pairs_lost_and_the_shares_removed() -> None:
    validator = PresortValidator(Combination.MIN, [0.01, 0.1])
    metrics = validator.validate(DECISIONS, [0.9, 0.5, 0.2, 0.01])
    none_lost, one_lost = metrics.thresholds
    assert (none_lost.threshold, none_lost.accepted_lost) == (0.01, 0)
    assert none_lost.recall_of_accepted == 1.0
    assert none_lost.decided_removed_share == 0.0
    assert none_lost.queue_removed_share == 0.0
    assert (one_lost.accepted_lost, one_lost.recall_of_accepted) == (1, 0.5)
    assert one_lost.decided_removed_share == pytest.approx(0.5)
    assert one_lost.queue_removed_share == pytest.approx(0.25)


def test_the_chosen_combination_decides_the_thresholds() -> None:
    mean = PresortValidator(Combination.MEAN, [0.25]).validate(DECISIONS, []).thresholds[0]
    assert (mean.accepted_lost, mean.queue_removed_share) == (0, None)


def test_baselines_are_ranked_only_when_every_decision_has_them() -> None:
    with_baselines = [
        decision(True, 0.9, 0.8, cosine=0.9, nli_min=0.5),
        decision(False, 0.1, 0.2, cosine=0.7, nli_min=0.9),
    ]
    ranked = PresortValidator(Combination.MIN, [0.5]).validate(with_baselines, [])
    assert set(ranked.rankings) == {"p_same_min", "p_same_mean", "cosine", "nli_min"}
    assert ranked.rankings["cosine"].roc_auc == 1.0
    assert ranked.rankings["nli_min"].roc_auc == 0.0
    mixed = PresortValidator(Combination.MIN, [0.5]).validate(
        [*with_baselines, decision(True, 0.5, 0.5)], []
    )
    assert set(mixed.rankings) == {"p_same_min", "p_same_mean"}


def test_no_decisions_give_empty_metrics() -> None:
    metrics = PresortValidator(Combination.MIN, [0.5]).validate([], [0.3])
    assert (metrics.pairs, metrics.accepted) == (0, 0)
    assert metrics.rankings["p_same_min"].roc_auc is None
    assert metrics.thresholds[0].recall_of_accepted is None
    assert metrics.thresholds[0].queue_removed_share == 1.0
