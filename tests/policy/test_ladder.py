"""Ladder tests; the monotonicity properties are over generated ladders of every kind (D8)."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from banhammer.core.sanctions import Sanction, SanctionLadderSpec
from banhammer.policy import SanctionLadder
from policy_builders import (
    BAN,
    CONTENT,
    T1,
    T2,
    T3,
    T4,
    community_ladder,
    ladders,
    priors,
    standard_ladder,
)


@pytest.mark.parametrize(
    ("prior", "band"),
    [(0, 0), (1, 1), (2, 1), (3, 2), (4, 2), (500, 2)],
)
def test_the_band_of_a_prior_count_follows_the_floors(prior: int, band: int) -> None:
    assert SanctionLadder(standard_ladder()).band_of(prior) == band


@pytest.mark.parametrize(
    ("severity", "prior", "expected"),
    [
        (1, 0, T1),
        (1, 2, T2),
        (1, 3, T3),
        (2, 0, T2),
        (2, 3, T4),
        (3, 0, T3),
        (3, 1, T4),
        (3, 99, T4),
    ],
)
def test_the_sanction_is_the_cell_of_the_severity_row_and_the_band_column(
    severity: int, prior: int, expected: Sanction
) -> None:
    assert SanctionLadder(standard_ladder()).sanction_for(severity, prior) == expected


def test_a_community_ladder_may_hold_a_content_action_and_a_ban() -> None:
    ladder = SanctionLadder(community_ladder())
    assert ladder.sanction_for(1, 0) == CONTENT
    assert ladder.sanction_for(3, 2) == BAN


def test_a_single_band_ladder_ignores_history() -> None:
    spec = SanctionLadderSpec(prior_band_floors=(0,), timeouts={1: (T1,), 2: (T2,), 3: (T3,)})
    ladder = SanctionLadder(spec)
    assert {ladder.sanction_for(2, prior) for prior in (0, 1, 100)} == {T2}


@given(spec=ladders(), prior=priors, severity=st.integers(min_value=1, max_value=2))
def test_a_higher_severity_never_gives_a_milder_sanction(
    spec: SanctionLadderSpec, prior: int, severity: int
) -> None:
    ladder = SanctionLadder(spec)
    assert (
        ladder.sanction_for(severity + 1, prior).order_key
        >= ladder.sanction_for(severity, prior).order_key
    )


@given(spec=ladders(), prior=priors, severity=st.integers(min_value=1, max_value=3))
def test_more_prior_violations_never_give_a_milder_sanction(
    spec: SanctionLadderSpec, prior: int, severity: int
) -> None:
    ladder = SanctionLadder(spec)
    assert (
        ladder.sanction_for(severity, prior + 1).order_key
        >= ladder.sanction_for(severity, prior).order_key
    )
