"""Counts over the labels of a hosted Step-B run: verdicts, agreement, failures and cache hits.

Functional module: metric formulas over the records of one run, with no state.
"""

from collections import Counter
from collections.abc import Sequence

from banhammer.core.constants import Verdict
from banhammer.labeling.stepb_labelling_records import AgreementCounts, ModelRun, PairLabel
from banhammer.labeling.stepb_records import StepBFailure
from banhammer.labeling.stepb_scorer import count_prompt_cache
from banhammer.labeling.verdict_step import VerdictResult


def count_final_verdicts(labels: Sequence[PairLabel]) -> dict[Verdict, int]:
    """The labelled pairs by final verdict; a pair the lead left without a label is not counted."""
    counts = Counter(label.verdict for label in labels)
    return {verdict: counts[verdict] for verdict in Verdict}


def count_agreement(labels: Sequence[PairLabel]) -> AgreementCounts:
    """How often the two models agreed over the pairs with a hit that both answered.

    A pair with no hit needed no call, so it is no evidence of agreement and is left out.
    """
    compared = [label for label in labels if label.hit_rule_ids and label.agree is not None]
    agreed = sum(bool(label.agree) for label in compared)
    fully = sum(bool(label.fully_agree) for label in compared)
    gaps = Counter(label.verdict_gap for label in compared if not label.agree)
    return AgreementCounts(
        compared_pairs=len(compared),
        agreed_pairs=agreed,
        agreement_rate=agreed / len(compared) if compared else None,
        fully_agreed_pairs=fully,
        full_agreement_rate=fully / len(compared) if compared else None,
        disagreements_by_gap={gap: gaps[gap] for gap in range(1, len(Verdict))},
    )


def count_model_run(
    verdicts: Sequence[Verdict | None],
    failures: Sequence[StepBFailure | None],
    results: Sequence[VerdictResult],
    transient_failures: int,
) -> ModelRun:
    """What one model did: its `verdicts` and `failures` per pair asked, and its `results`."""
    answered = Counter(verdicts)
    refused = Counter(failures)
    return ModelRun(
        verdicts={verdict: answered[verdict] for verdict in Verdict},
        unanswered={failure: refused[failure] for failure in StepBFailure},
        answers_from_cache=sum(result.from_cache for result in results),
        answers_from_judge=sum(not result.from_cache for result in results),
        transient_failures=transient_failures,
        prompt_cache=count_prompt_cache(results),
    )
