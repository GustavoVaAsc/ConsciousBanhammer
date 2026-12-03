from datetime import timedelta

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from banhammer.core.constants import Verdict
from banhammer.policy import (
    Action,
    Basis,
    InvalidDecisionError,
    InvalidGridPairError,
    PolicyCase,
    PolicyDecision,
    ViolationHistory,
)
from policy_builders import D7_GRID, rule


@given(
    verdict=st.sampled_from(list(Verdict)),
    severity=st.integers(min_value=-3, max_value=8),
)
def test_a_case_exists_exactly_for_the_pairs_of_the_d7_grid(
    verdict: Verdict, severity: int
) -> None:
    history = ViolationHistory(prior_violations=0)
    if severity in D7_GRID[verdict]:
        case = PolicyCase(verdict=verdict, severity=severity, rule=rule(), history=history)
        assert (case.verdict, case.severity) == (verdict, severity)
    else:
        with pytest.raises(InvalidGridPairError):
            PolicyCase(verdict=verdict, severity=severity, rule=rule(), history=history)


def test_the_grid_error_names_the_pair() -> None:
    with pytest.raises(InvalidGridPairError, match=r"V0.*3"):
        PolicyCase(
            verdict=Verdict.V0,
            severity=3,
            rule=None,
            history=ViolationHistory(prior_violations=0),
        )


def test_prior_violations_cannot_be_negative() -> None:
    with pytest.raises(ValidationError):
        ViolationHistory(prior_violations=-1)


def test_records_are_frozen_and_reject_unknown_keys() -> None:
    history = ViolationHistory(prior_violations=2)
    with pytest.raises(ValidationError):
        history.prior_violations = 3  # type: ignore[misc]
    with pytest.raises(ValidationError):
        ViolationHistory.model_validate({"prior_violations": 2, "window_days": 30})


def test_a_timeout_decision_carries_its_length() -> None:
    decision = PolicyDecision(
        action=Action.TIMEOUT, duration=timedelta(days=3), basis=Basis.LADDER_TABLE
    )
    assert decision.model_dump(mode="json")["duration"] == "P3D"


@pytest.mark.parametrize(
    ("action", "duration"),
    [
        (Action.TIMEOUT, None),
        (Action.TIMEOUT, timedelta(0)),
        (Action.TIMEOUT, timedelta(minutes=-5)),
        (Action.BAN, timedelta(days=1)),
        (Action.CONTENT_ACTION, timedelta(days=1)),
        (Action.HUMAN_REVIEW, timedelta(days=1)),
    ],
)
def test_a_decision_has_a_positive_length_exactly_when_it_is_a_timeout(
    action: Action, duration: timedelta | None
) -> None:
    with pytest.raises(InvalidDecisionError):
        PolicyDecision(action=action, duration=duration, basis=Basis.LADDER_TABLE)


@pytest.mark.parametrize("action", [Action.BAN, Action.CONTENT_ACTION, Action.NO_ACTION])
def test_a_decision_without_a_length_is_valid_for_the_other_actions(action: Action) -> None:
    assert PolicyDecision(action=action, basis=Basis.VERDICT_BAN).duration is None
