"""Fixed facts of the policy engine: the section name, the actions and their order, the bases."""

from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType

POLICY_SECTION = "policy"


class Action(StrEnum):
    """What the engine returns for one message (proposal 5.3, D31, D32, D40, D41).

    The first four members are the order of actions, from the mildest to the strictest; `rank`
    is the position on it, and a timeout is ordered by its duration within its rank.
    `HUMAN_REVIEW` and `REMOVE_AND_POINT_TO_HELP` sit outside the order: the first hands the
    case to a moderator, the second answers a person in distress and is never a sanction.
    Neither can appear in a sanction ladder (`SanctionKind` has no such member).
    """

    NO_ACTION = "no_action"
    CONTENT_ACTION = "content_action"
    TIMEOUT = "timeout"
    BAN = "ban"
    HUMAN_REVIEW = "human_review"
    REMOVE_AND_POINT_TO_HELP = "remove_and_point_to_help"

    @property
    def rank(self) -> int | None:
        """Position on the order of actions, or `None` for an action outside the order."""
        return ACTION_RANKS.get(self)

    @property
    def is_sanction(self) -> bool:
        """Whether the action is a sanction on the user: a timeout or a ban."""
        return self in SANCTIONS


ORDERED_ACTIONS: tuple[Action, ...] = (
    Action.NO_ACTION,
    Action.CONTENT_ACTION,
    Action.TIMEOUT,
    Action.BAN,
)
ACTION_RANKS: Mapping[Action, int] = MappingProxyType(
    {action: rank for rank, action in enumerate(ORDERED_ACTIONS)}
)
SANCTIONS: frozenset[Action] = frozenset({Action.TIMEOUT, Action.BAN})


class Basis(StrEnum):
    """Why the engine chose the action: the branch of the decision flow of section 6.4."""

    VERDICT_NO_VIOLATION = "verdict_no_violation"
    VERDICT_CONTENT = "verdict_content"
    CRISIS_RULE = "crisis_rule"
    DISCRETION_FLAG = "discretion_flag"
    SANCTION_HINT = "sanction_hint"
    VERDICT_BAN = "verdict_ban"
    LADDER_TABLE = "ladder_table"
