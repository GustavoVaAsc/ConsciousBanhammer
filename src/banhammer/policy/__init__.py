"""S6 policy engine: turns a verdict, a severity, the cited rule and history into an action (D8).

`policy` imports `core` and, through its public exports, `rules`. `PolicyEngine` is pure: no I/O,
no clock and no hidden state, so the prior violations come in as a `ViolationHistory`. There is no
DVC stage yet; the stage that runs the engine over predictions waits for the S5 outputs.
"""

from banhammer.policy.constants import POLICY_SECTION, Action, Basis
from banhammer.policy.engine import PolicyEngine
from banhammer.policy.errors import (
    DuplicateRulesetError,
    InvalidDecisionError,
    InvalidGridPairError,
    MissingRuleError,
    PolicyError,
    UnknownSanctionHintError,
)
from banhammer.policy.hints import SanctionHintReader
from banhammer.policy.ladder import SanctionLadder
from banhammer.policy.records import PolicyCase, PolicyDecision, ViolationHistory
from banhammer.policy.settings import PolicySettings

__all__ = [
    "POLICY_SECTION",
    "Action",
    "Basis",
    "DuplicateRulesetError",
    "InvalidDecisionError",
    "InvalidGridPairError",
    "MissingRuleError",
    "PolicyCase",
    "PolicyDecision",
    "PolicyEngine",
    "PolicyError",
    "PolicySettings",
    "SanctionHintReader",
    "SanctionLadder",
    "UnknownSanctionHintError",
    "ViolationHistory",
]
