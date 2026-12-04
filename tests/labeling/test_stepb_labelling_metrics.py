import pytest

from banhammer.core.constants import Verdict
from banhammer.labeling import (
    PairLabel,
    StepBFailure,
    VerdictAnswer,
    VerdictResult,
    count_agreement,
    count_final_verdicts,
    count_model_run,
    pass_label,
)


def label(pair_id: str, lead: Verdict | None, second: Verdict | None) -> PairLabel:
    def severity(verdict: Verdict | None) -> int | None:
        return None if verdict is None else min(verdict.valid_severities)

    def rules(verdict: Verdict | None) -> tuple[str, ...] | None:
        return None if verdict is None else (() if verdict is Verdict.V0 else ("alpha-01",))

    return PairLabel(
        pair_id=pair_id,
        hit_rule_ids=("alpha-01",),
        verdict=lead,
        severity=severity(lead),
        rule_ids=rules(lead),
        lead_failure=StepBFailure.REFUSED if lead is None else None,
        second_verdict=second,
        second_severity=severity(second),
        second_rule_ids=rules(second),
        second_failure=StepBFailure.FAILED if second is None else None,
        agree=None if lead is None or second is None else lead is second,
    )


LABELS = [
    pass_label("a|0"),
    label("a|1", Verdict.V1, Verdict.V1),
    label("a|2", Verdict.V1, Verdict.V2),
    label("a|3", Verdict.V0, Verdict.V3),
    label("a|4", None, Verdict.V1),
    label("a|5", Verdict.V2, None),
]


def test_agreement_is_counted_over_the_pairs_both_models_answered_and_were_asked() -> None:
    counts = count_agreement(LABELS)
    assert (counts.compared_pairs, counts.agreed_pairs) == (3, 1)
    assert counts.agreement_rate == pytest.approx(1 / 3)
    assert counts.fully_agreed_pairs == 1
    assert counts.full_agreement_rate == pytest.approx(1 / 3)
    assert counts.disagreements_by_gap == {1: 1, 2: 0, 3: 1}


def test_there_is_no_agreement_rate_when_no_pair_was_answered_by_both() -> None:
    counts = count_agreement([pass_label("a|0"), label("a|1", None, Verdict.V1)])
    assert (counts.compared_pairs, counts.agreed_pairs, counts.agreement_rate) == (0, 0, None)
    assert (counts.fully_agreed_pairs, counts.full_agreement_rate) == (0, None)


def test_the_final_verdicts_count_the_passes_and_leave_out_the_unlabelled_pairs() -> None:
    assert count_final_verdicts(LABELS) == {
        Verdict.V0: 2,
        Verdict.V1: 2,
        Verdict.V2: 1,
        Verdict.V3: 0,
    }


def result(*, from_cache: bool, cached: int | None) -> VerdictResult:
    return VerdictResult(
        answer=VerdictAnswer(verdict=Verdict.V0, severity=0, rule_ids=(), discretion_used=False),
        token_probability=0.9,
        from_cache=from_cache,
        prompt_tokens=10,
        cached_prompt_tokens=cached,
    )


def test_a_model_run_counts_its_answers_its_failures_and_its_prompt_cache() -> None:
    hit_labels = [label for label in LABELS if label.hit_rule_ids]
    run = count_model_run(
        [label.verdict for label in hit_labels],
        [label.lead_failure for label in hit_labels],
        [result(from_cache=True, cached=None), result(from_cache=False, cached=4)],
        transient_failures=2,
    )
    assert run.verdicts == {Verdict.V0: 1, Verdict.V1: 2, Verdict.V2: 1, Verdict.V3: 0}
    assert run.unanswered[StepBFailure.REFUSED] == 1
    assert sum(run.unanswered.values()) == 1
    assert (run.answers_from_cache, run.answers_from_judge, run.transient_failures) == (1, 1, 2)
    assert run.prompt_cache.calls == 2
    assert run.prompt_cache.cached_share == pytest.approx(0.4)
    assert run.prompt_cache.calls_without_figure == 1


def test_full_agreement_needs_the_same_severity_and_the_same_cited_rules() -> None:
    same = label("a|1", Verdict.V1, Verdict.V1)
    assert same.fully_agree is True
    assert same.model_copy(update={"second_severity": 2}).fully_agree is False
    assert same.model_copy(update={"second_rule_ids": ("alpha-02",)}).fully_agree is False
    assert (
        same.model_copy(update={"second_rule_ids": ("alpha-02", "alpha-01")}).fully_agree is False
    )
    assert label("a|2", Verdict.V1, Verdict.V2).fully_agree is False
    assert label("a|3", None, Verdict.V1).fully_agree is None
