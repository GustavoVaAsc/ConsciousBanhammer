"""Exceptions of the policy subpackage."""

from banhammer.core.errors import BanhammerError


class PolicyError(BanhammerError):
    """Base class of the exceptions of the policy subpackage."""


class InvalidGridPairError(PolicyError):
    """A (verdict, severity) pair lies outside the valid grid of D7."""


class MissingRuleError(PolicyError):
    """A verdict from V1 up came without the rule it cites, so the engine cannot decide."""


class UnknownSanctionHintError(PolicyError):
    """A rule states a sanction hint that `policy.hint_actions` does not map to an action."""


class InvalidDecisionError(PolicyError):
    """A decision has a duration without being a timeout, or a timeout without a positive one."""


class DuplicateRulesetError(PolicyError):
    """Two rulesets given to the engine share an id, so one could replace the other's ladder."""
