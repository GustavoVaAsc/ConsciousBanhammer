from banhammer import policy
from banhammer.core.constants import SanctionKind
from banhammer.policy import Action


def test_every_name_in_all_resolves() -> None:
    assert all(hasattr(policy, name) for name in policy.__all__)
    assert len(set(policy.__all__)) == len(policy.__all__)


def test_the_action_ladder_is_ordered_from_no_action_to_ban() -> None:
    ordered = sorted((a for a in Action if a.rank is not None), key=lambda a: a.rank or 0)
    assert [a.value for a in ordered] == ["no_action", "content_action", "timeout", "ban"]


def test_human_review_and_help_sit_outside_the_order() -> None:
    assert Action.HUMAN_REVIEW.rank is None
    assert Action.REMOVE_AND_POINT_TO_HELP.rank is None
    assert not Action.HUMAN_REVIEW.is_sanction
    assert not Action.REMOVE_AND_POINT_TO_HELP.is_sanction


def test_only_timeouts_and_ban_are_sanctions() -> None:
    assert {a for a in Action if a.is_sanction} == {Action.TIMEOUT, Action.BAN}


def test_every_kind_a_ladder_can_hold_is_an_action_and_keeps_its_order() -> None:
    kinds = sorted(SanctionKind, key=lambda kind: kind.rank)
    ranks = [Action(kind.value).rank or 0 for kind in kinds]
    assert 0 not in ranks
    assert ranks == sorted(set(ranks))
