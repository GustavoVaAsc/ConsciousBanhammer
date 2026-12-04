"""Scores the verdicts of the two steps against the owner's labels.

Functional module: metric formulas over the results of one run, with no state.
"""

from collections.abc import Sequence

from banhammer.core.constants import Verdict
from banhammer.labeling.stepb_records import (
    PairResult,
    RuleAgreement,
    StepBFailure,
    StepBPromptCache,
    StepBScores,
    StepBUnanswered,
    ViolationScore,
)
from banhammer.labeling.verdict_step import VerdictResult


def score_results(results: Sequence[PairResult]) -> StepBScores:
    """The scores of the answered pairs among `results`; a pair with no verdict is left out."""
    answered = [result for result in results if result.verdict is not None]
    correct = sum(result.verdict is result.owner_verdict for result in answered)
    return StepBScores(
        answered_pairs=len(answered),
        correct_pairs=correct,
        accuracy=_ratio(correct, len(answered)),
        violation=_violation_score(answered),
        confusion=_confusion(answered),
        rule_agreement=_rule_agreement(answered),
        violations_without_hit=sum(
            _owner_found_violation(result) and not result.hit_rule_ids for result in results
        ),
    )


def count_unanswered(results: Sequence[PairResult]) -> StepBUnanswered:
    """How many pairs `results` leaves without a verdict, by reason and by the owner's verdict."""
    failed = [result for result in results if result.failure is not None]
    return StepBUnanswered(
        refused=_with_failure(failed, StepBFailure.REFUSED),
        truncated=_with_failure(failed, StepBFailure.TRUNCATED),
        logprob_error=_with_failure(failed, StepBFailure.LOGPROB_ERROR),
        citation_error=_with_failure(failed, StepBFailure.CITATION_ERROR),
        failed=_with_failure(failed, StepBFailure.FAILED),
        violations=sum(_owner_found_violation(result) for result in failed),
        clean=sum(not _owner_found_violation(result) for result in failed),
    )


def count_prompt_cache(answers: Sequence[VerdictResult]) -> StepBPromptCache:
    """The prompt tokens of `answers` and how many of them the provider served from its cache."""
    known = [answer for answer in answers if answer.cached_prompt_tokens is not None]
    cached = sum(answer.cached_prompt_tokens or 0 for answer in known)
    return StepBPromptCache(
        calls=len(answers),
        prompt_tokens=sum(answer.prompt_tokens for answer in answers),
        cached_tokens=cached,
        cached_share=_ratio(cached, sum(answer.prompt_tokens for answer in known)),
        calls_without_figure=len(answers) - len(known),
    )


def _with_failure(failed: Sequence[PairResult], reason: StepBFailure) -> int:
    return sum(result.failure is reason for result in failed)


def _owner_found_violation(result: PairResult) -> bool:
    return result.owner_verdict is not Verdict.V0


def _predicted_violation(result: PairResult) -> bool:
    return result.verdict is not None and result.verdict is not Verdict.V0


def _violation_score(answered: Sequence[PairResult]) -> ViolationScore:
    true_positives = sum(
        _owner_found_violation(result) and _predicted_violation(result) for result in answered
    )
    false_positives = sum(
        not _owner_found_violation(result) and _predicted_violation(result) for result in answered
    )
    false_negatives = sum(
        _owner_found_violation(result) and not _predicted_violation(result) for result in answered
    )
    return ViolationScore(
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
        true_negatives=len(answered) - true_positives - false_positives - false_negatives,
        precision=_ratio(true_positives, true_positives + false_positives),
        recall=_ratio(true_positives, true_positives + false_negatives),
    )


def _confusion(answered: Sequence[PairResult]) -> dict[Verdict, dict[Verdict, int]]:
    return {
        owner: {
            judge: sum(
                result.owner_verdict is owner and result.verdict is judge for result in answered
            )
            for judge in Verdict
        }
        for owner in Verdict
    }


def _rule_agreement(answered: Sequence[PairResult]) -> RuleAgreement:
    both = [
        result
        for result in answered
        if _owner_found_violation(result) and _predicted_violation(result)
    ]
    return RuleAgreement(
        pairs=len(both),
        primary_agree=sum(result.rule_ids[0] == result.owner_rule_ids[0] for result in both),
        any_agree=sum(bool(set(result.rule_ids) & set(result.owner_rule_ids)) for result in both),
    )


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None
