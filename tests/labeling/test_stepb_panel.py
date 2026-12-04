from pathlib import Path

import pytest

from banhammer.labeling import (
    Budget,
    BudgetExceededError,
    HitReading,
    JudgeAttemptsExhaustedError,
    JudgeRejectedError,
    JudgeTruncatedError,
    StepBFailure,
    VerdictCitationError,
    VerdictItem,
    VerdictLogprobError,
    failure_of,
)
from stage1_double import target_of, verdict_answer
from stepb_double import LEAD_MODEL, SECOND_MODEL, answering, panel_for

ITEM = VerdictItem(pair_id="alpha|m1", ruleset_id="alpha", parent=None, message="<t1>")
HITS = (HitReading(rule_id="alpha-01", p_yes=0.9), HitReading(rule_id="alpha-02", p_yes=0.4))
V1 = verdict_answer("V1", 1, ["alpha-01"])
V2 = verdict_answer("V2", 2, ["alpha-02"])


def test_both_models_are_asked_about_the_same_hits_with_the_same_shuffle(tmp_path: Path) -> None:
    lead, second = answering(V1), answering(V2)
    panel, cache = panel_for(tmp_path, lead, second)
    answer = panel.ask(ITEM, HITS)
    cache.close()
    assert answer.lead.result is not None and answer.second.result is not None
    assert answer.lead.result.answer.verdict.value == "V1"
    assert answer.second.result.answer.verdict.value == "V2"
    assert answer.lead.failure is None and answer.second.failure is None
    assert [request.model for request in lead.requests] == [LEAD_MODEL.model]
    assert [request.model for request in second.requests] == [SECOND_MODEL.model]
    assert lead.requests[0].revision == LEAD_MODEL.revision
    assert second.requests[0].revision == SECOND_MODEL.revision
    assert target_of(lead.requests[0]) == target_of(second.requests[0]) == "<t1>"
    assert lead.requests[0].user == second.requests[0].user


def test_a_lead_that_refuses_leaves_a_failure_and_the_second_opinion_is_still_asked(
    tmp_path: Path,
) -> None:
    panel, cache = panel_for(tmp_path, answering(V1, {"<t1>": "refused"}), answering(V2))
    answer = panel.ask(ITEM, HITS)
    cache.close()
    assert answer.lead.result is None
    assert answer.lead.failure is StepBFailure.REFUSED
    assert answer.second.result is not None
    assert answer.second.failure is None


def test_a_second_opinion_that_fails_does_not_touch_the_lead(tmp_path: Path) -> None:
    panel, cache = panel_for(tmp_path, answering(V1), answering(V2, {"<t1>": "garbled"}))
    answer = panel.ask(ITEM, HITS)
    cache.close()
    assert answer.lead.result is not None
    assert answer.second.result is None
    assert answer.second.failure is StepBFailure.FAILED


def test_the_models_share_one_budget_and_a_spent_budget_stops_the_run(tmp_path: Path) -> None:
    spent = Budget(0.1, spent=0.08, max_call_cost=0.05, unit="USD")
    panel, cache = panel_for(tmp_path, answering(V1), answering(V2), spent)
    with pytest.raises(BudgetExceededError):
        panel.ask(ITEM, HITS)
    cache.close()


def test_the_dollars_come_from_the_one_shared_budget_and_the_failures_from_each_client(
    tmp_path: Path,
) -> None:
    panel, cache = panel_for(tmp_path, answering(V1), answering(V2))
    panel.ask(ITEM, HITS)
    cache.close()
    assert panel.cost_usd_this_run == 2.0
    assert panel.cost_usd_total == 2.0
    assert (panel.lead_usage.transient_failures, panel.second_usage.transient_failures) == (0, 0)


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        (JudgeRejectedError("x"), StepBFailure.REFUSED),
        (JudgeTruncatedError("x"), StepBFailure.TRUNCATED),
        (VerdictLogprobError("x"), StepBFailure.LOGPROB_ERROR),
        (VerdictCitationError("x"), StepBFailure.CITATION_ERROR),
        (JudgeAttemptsExhaustedError("x"), StepBFailure.FAILED),
    ],
)
def test_every_way_a_pair_is_left_unanswered_has_a_reason(
    failure: Exception, reason: StepBFailure
) -> None:
    assert failure_of(failure) is reason
