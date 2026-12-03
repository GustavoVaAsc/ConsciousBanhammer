"""The deterministic policy engine g(v, s, n, h) of section 6.4 (D8, D31, D32, D40, D41)."""

from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import Self

from banhammer.core.constants import Verdict
from banhammer.core.text import clip
from banhammer.policy.constants import Action, Basis
from banhammer.policy.errors import DuplicateRulesetError, MissingRuleError
from banhammer.policy.hints import SanctionHintReader
from banhammer.policy.ladder import SanctionLadder
from banhammer.policy.records import PolicyCase, PolicyDecision
from banhammer.policy.settings import PolicySettings
from banhammer.rules import RuleRecord, Ruleset


class PolicyEngine:
    """Turns the classifier output for one message into the action to take.

    The flow, in order: V0 is no action, even on a crisis rule, because it is not a hit; a hit
    (V1 or higher) on a crisis rule is answered with help whatever else holds (D40); V1 is a
    content action and history never escalates it (D31); from V2 up, the discretion flag routes
    to human review even when the rule states a sanction (D32), then a sanction hint overrides
    the table, then V3 is a ban and V2 takes its sanction from the ladder.

    The ladder is the one of the cited rule's ruleset when that ruleset brings its own (D41),
    and the standard ladder otherwise. Only the V2 step reads it: crisis rules, V0, V1, the
    discretion flag, hints and V3 are the same for every community, and no ladder can change
    them. Nothing is stored: the same case always gets the same decision.
    """

    def __init__(
        self,
        standard_ladder: SanctionLadder,
        community_ladders: Mapping[str, SanctionLadder],
        hints: SanctionHintReader,
        crisis_rule_ids: frozenset[str],
    ) -> None:
        """Take the standard ladder, the ladders by ruleset id, the hint reader and crisis ids."""
        self._standard_ladder = standard_ladder
        self._community_ladders = MappingProxyType(dict(community_ladders))
        self._hints = hints
        self._crisis_rule_ids = crisis_rule_ids

    @classmethod
    def from_settings(cls, settings: PolicySettings, rulesets: Iterable[Ruleset] = ()) -> Self:
        """Build the engine from the `policy` section and the rulesets the cases may cite.

        A ruleset with a `sanctions` block gets its own ladder; a ruleset without one, and a
        rule of a ruleset not listed, get the standard ladder (D41).

        Raises:
            DuplicateRulesetError: Two of the rulesets have the same id.
        """
        return cls(
            SanctionLadder(settings.ladder),
            _community_ladders(rulesets),
            SanctionHintReader(settings.hint_actions),
            frozenset(settings.crisis_rule_ids),
        )

    def decide(self, case: PolicyCase) -> PolicyDecision:
        """The action for `case`, with the branch of the flow that chose it.

        Raises:
            MissingRuleError: The verdict is V1 or higher and cites no rule.
            UnknownSanctionHintError: The cited rule has a hint the settings do not map.
        """
        if case.verdict is Verdict.V0:
            return PolicyDecision(action=Action.NO_ACTION, basis=Basis.VERDICT_NO_VIOLATION)
        if case.rule is None:
            message = f"verdict {case.verdict} cites no rule"
            raise MissingRuleError(message)
        if case.rule.rule_id in self._crisis_rule_ids:
            return PolicyDecision(action=Action.REMOVE_AND_POINT_TO_HELP, basis=Basis.CRISIS_RULE)
        if case.verdict is Verdict.V1:
            return PolicyDecision(action=Action.CONTENT_ACTION, basis=Basis.VERDICT_CONTENT)
        return self._decide_sanction(case, case.rule)

    def _decide_sanction(self, case: PolicyCase, rule: RuleRecord) -> PolicyDecision:
        if rule.discretion_flag:
            return PolicyDecision(action=Action.HUMAN_REVIEW, basis=Basis.DISCRETION_FLAG)
        if rule.sanction_hint is not None:
            return PolicyDecision.of_sanction(
                self._hints.read(rule.sanction_hint), Basis.SANCTION_HINT
            )
        if case.verdict is Verdict.V3:
            return PolicyDecision(action=Action.BAN, basis=Basis.VERDICT_BAN)
        ladder = self._community_ladders.get(rule.ruleset_id, self._standard_ladder)
        sanction = ladder.sanction_for(case.severity, case.history.prior_violations)
        return PolicyDecision.of_sanction(sanction, Basis.LADDER_TABLE)


def _community_ladders(rulesets: Iterable[Ruleset]) -> dict[str, SanctionLadder]:
    ladders: dict[str, SanctionLadder] = {}
    seen: set[str] = set()
    for ruleset in rulesets:
        if ruleset.ruleset_id in seen:
            message = f"ruleset id {clip(ruleset.ruleset_id)} is given twice"
            raise DuplicateRulesetError(message)
        seen.add(ruleset.ruleset_id)
        if ruleset.sanctions is not None:
            ladders[ruleset.ruleset_id] = SanctionLadder(ruleset.sanctions)
    return ladders
