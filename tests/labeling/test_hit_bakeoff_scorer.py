import pytest

from banhammer.labeling import (
    BakeoffScorer,
    DevSource,
    HitReading,
    ScannedPair,
    ThresholdScore,
)


def scanned(pair_id: str, half: DevSource, violation: bool, **p_yes: float) -> ScannedPair:
    return ScannedPair(
        pair_id=pair_id,
        half=half,
        violation=violation,
        readings=tuple(HitReading(rule_id=rule, p_yes=p) for rule, p in p_yes.items()),
    )


UNIFORM = DevSource.UNIFORM
HIT = DevSource.HIT
PAIRS = [
    scanned("a|1", UNIFORM, False, r1=0.99, r2=0.2),
    scanned("a|2", UNIFORM, False, r1=0.4, r2=0.1),
    scanned("a|3", UNIFORM, True, r1=0.95, r2=0.9),
    scanned("b|4", HIT, False, r1=0.6, r2=0.97),
    scanned("b|5", HIT, True, r1=0.3, r2=0.45),
    scanned("b|6", HIT, True, r1=0.5, r2=0.1),
]


def row(scores: tuple[ThresholdScore, ...], threshold: float) -> ThresholdScore:
    return next(score for score in scores if score.threshold == threshold)


def test_a_pair_is_flagged_when_its_largest_p_yes_is_at_least_the_threshold() -> None:
    scores = BakeoffScorer([0.5, 0.9]).score(PAIRS)
    half = row(scores.overall.thresholds, 0.5)
    assert (half.true_positives, half.false_positives, half.false_negatives) == (2, 2, 1)
    assert half.precision == pytest.approx(0.5)
    assert half.recall == pytest.approx(2 / 3)
    strict = row(scores.overall.thresholds, 0.9)
    assert (strict.true_positives, strict.false_positives, strict.false_negatives) == (1, 2, 2)
    assert strict.precision == pytest.approx(1 / 3)
    assert strict.recall == pytest.approx(1 / 3)


def test_a_p_yes_equal_to_the_threshold_flags_the_pair() -> None:
    scores = BakeoffScorer([0.5]).score(PAIRS)
    assert row(scores.by_half[HIT].thresholds, 0.5).true_positives == 1


def test_the_overall_table_counts_all_pairs_and_the_halves_count_their_own() -> None:
    scores = BakeoffScorer([0.5]).score(PAIRS)
    assert (scores.overall.pairs, scores.overall.violations) == (6, 3)
    assert (scores.by_half[UNIFORM].pairs, scores.by_half[UNIFORM].violations) == (3, 1)
    assert (scores.by_half[HIT].pairs, scores.by_half[HIT].violations) == (3, 2)
    totals = [
        sum(getattr(row(scores.by_half[half].thresholds, 0.5), field) for half in DevSource)
        for field in ("true_positives", "false_positives", "false_negatives")
    ]
    overall = row(scores.overall.thresholds, 0.5)
    assert totals == [overall.true_positives, overall.false_positives, overall.false_negatives]


def test_precision_and_recall_are_null_when_nothing_is_flagged_or_nothing_is_a_violation() -> None:
    nothing_flagged = BakeoffScorer([0.99]).score([scanned("a|1", UNIFORM, True, r1=0.2)])
    score = row(nothing_flagged.overall.thresholds, 0.99)
    assert (score.precision, score.recall) == (None, 0.0)
    no_violation = BakeoffScorer([0.5]).score([scanned("a|1", UNIFORM, False, r1=0.7)])
    score = row(no_violation.overall.thresholds, 0.5)
    assert (score.precision, score.recall) == (0.0, None)


def test_a_half_with_no_pair_is_reported_with_zero_counts() -> None:
    scores = BakeoffScorer([0.5]).score([scanned("a|1", UNIFORM, False, r1=0.1)])
    assert scores.by_half[HIT].pairs == 0
    assert row(scores.by_half[HIT].thresholds, 0.5).true_positives == 0


def test_the_false_positive_hits_are_the_rules_of_clean_pairs_at_the_lowest_threshold() -> None:
    scores = BakeoffScorer([0.5, 0.9]).score(PAIRS)
    assert [(hit.pair_id, hit.rule_id, hit.p_yes) for hit in scores.false_positive_hits] == [
        ("a|1", "r1", 0.99),
        ("b|4", "r2", 0.97),
        ("b|4", "r1", 0.6),
    ]


def test_a_rule_hit_of_a_violation_is_never_a_false_positive_hit() -> None:
    scores = BakeoffScorer([0.5]).score(PAIRS)
    assert {hit.pair_id for hit in scores.false_positive_hits} == {"a|1", "b|4"}


def test_equal_p_yes_hits_are_listed_in_pair_then_rule_order() -> None:
    pairs = [scanned("b|2", UNIFORM, False, r2=0.8, r1=0.8), scanned("a|1", UNIFORM, False, r1=0.8)]
    scores = BakeoffScorer([0.5]).score(pairs)
    assert [(hit.pair_id, hit.rule_id) for hit in scores.false_positive_hits] == [
        ("a|1", "r1"),
        ("b|2", "r1"),
        ("b|2", "r2"),
    ]
