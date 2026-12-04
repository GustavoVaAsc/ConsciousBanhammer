import pytest

from banhammer.core.constants import Verdict
from banhammer.labeling import (
    PairResult,
    StepBFailure,
    VerdictResult,
    count_prompt_cache,
    count_unanswered,
    score_results,
)


def result(
    owner: Verdict,
    verdict: Verdict | None,
    *,
    owner_rules: tuple[str, ...] = (),
    rules: tuple[str, ...] = (),
    failure: StepBFailure | None = None,
) -> PairResult:
    return PairResult(
        pair_id="alpha|m",
        owner_verdict=owner,
        owner_rule_ids=owner_rules,
        hit_rule_ids=("r1",),
        verdict=verdict,
        rule_ids=rules,
        failure=failure,
    )


RESULTS = [
    result(Verdict.V1, Verdict.V1, owner_rules=("a", "b"), rules=("a",)),
    result(Verdict.V2, Verdict.V1, owner_rules=("a",), rules=("b",)),
    result(Verdict.V2, Verdict.V3, owner_rules=("a", "b"), rules=("c", "b")),
    result(Verdict.V1, Verdict.V0, owner_rules=("a",)),
    result(Verdict.V0, Verdict.V2, rules=("a",)),
    result(Verdict.V0, Verdict.V0).model_copy(update={"hit_rule_ids": ()}),
    result(Verdict.V0, Verdict.V0),
    result(Verdict.V1, Verdict.V0, owner_rules=("a",)).model_copy(update={"hit_rule_ids": ()}),
    result(Verdict.V3, None, owner_rules=("a",), failure=StepBFailure.REFUSED),
    result(Verdict.V0, None, failure=StepBFailure.TRUNCATED),
]


def test_accuracy_and_the_violation_score_count_the_answered_pairs_only() -> None:
    scores = score_results(RESULTS)
    assert (scores.answered_pairs, scores.correct_pairs) == (8, 3)
    assert scores.accuracy == pytest.approx(3 / 8)
    violation = scores.violation
    assert (violation.true_positives, violation.false_positives) == (3, 1)
    assert (violation.false_negatives, violation.true_negatives) == (2, 2)
    assert violation.precision == pytest.approx(3 / 4)
    assert violation.recall == pytest.approx(3 / 5)


def test_the_confusion_matrix_has_a_row_and_a_column_for_every_verdict() -> None:
    confusion = score_results(RESULTS).confusion
    assert set(confusion) == set(Verdict)
    assert all(set(row) == set(Verdict) for row in confusion.values())
    assert confusion[Verdict.V0][Verdict.V0] == 2
    assert confusion[Verdict.V0][Verdict.V2] == 1
    assert confusion[Verdict.V1][Verdict.V0] == 2
    assert confusion[Verdict.V2][Verdict.V1] == 1
    assert confusion[Verdict.V2][Verdict.V3] == 1
    assert sum(sum(row.values()) for row in confusion.values()) == 8


def test_rule_agreement_counts_the_pairs_that_are_violations_for_both() -> None:
    agreement = score_results(RESULTS).rule_agreement
    assert (agreement.pairs, agreement.primary_agree, agreement.any_agree) == (3, 1, 2)


def test_a_violation_without_a_hit_is_counted_apart_even_though_it_is_answered() -> None:
    assert score_results(RESULTS).violations_without_hit == 1


def test_the_unanswered_are_counted_by_reason_and_by_the_owners_verdict() -> None:
    unanswered = count_unanswered(RESULTS)
    assert (unanswered.refused, unanswered.truncated, unanswered.failed) == (1, 1, 0)
    assert (unanswered.violations, unanswered.clean) == (1, 1)


def test_nothing_answered_gives_no_ratio() -> None:
    scores = score_results([result(Verdict.V1, None, failure=StepBFailure.FAILED)])
    assert scores.accuracy is None
    assert (scores.violation.precision, scores.violation.recall) == (None, None)
    assert scores.rule_agreement.pairs == 0


def answer(prompt_tokens: int, cached: int | None) -> VerdictResult:
    return VerdictResult(
        answer=None,  # type: ignore[arg-type]
        token_probability=0.9,
        from_cache=False,
        prompt_tokens=prompt_tokens,
        cached_prompt_tokens=cached,
    )


def test_the_prompt_cache_sums_the_calls_and_leaves_the_unknown_out_of_the_share() -> None:
    cache = count_prompt_cache([answer(100, 60), answer(100, None), answer(200, 0), answer(50, 40)])
    assert (cache.calls, cache.prompt_tokens, cache.cached_tokens) == (4, 450, 100)
    assert cache.calls_without_figure == 1
    assert cache.cached_share == pytest.approx(100 / 350)


def test_a_run_with_no_cached_figure_has_no_share_and_counts_every_call_as_unknown() -> None:
    cache = count_prompt_cache([answer(100, None), answer(80, None)])
    assert (cache.prompt_tokens, cache.cached_tokens, cache.cached_share) == (180, 0, None)
    assert cache.calls_without_figure == 2


def test_no_answers_give_an_empty_prompt_cache() -> None:
    cache = count_prompt_cache([])
    assert (cache.calls, cache.prompt_tokens, cache.cached_share) == (0, 0, None)
