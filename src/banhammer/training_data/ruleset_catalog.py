"""The rulesets of the build: the definitions the models read, and what a row needs from them."""

from collections.abc import Iterable, Sequence

from banhammer.models import RuleEntry, RuleItem, RulesetDefinition
from banhammer.rules import Ruleset
from banhammer.training_data.errors import TrainingDataBuildError


class RulesetCatalog:
    """Looks up the platform of a ruleset and the type of a rule, and lists the definitions.

    The order of the rules of a ruleset is the order of the model's inputs (doc 6.1), so the
    definitions keep the order of the ruleset file.
    """

    def __init__(self, rulesets: Sequence[Ruleset]) -> None:
        """Index the rulesets by id."""
        self._rulesets = {ruleset.ruleset_id: ruleset for ruleset in rulesets}
        self._rule_types = {
            (ruleset.ruleset_id, rule.rule_id): rule.rule_type.value
            for ruleset in rulesets
            for rule in ruleset.rules
        }

    def require(self, ruleset_ids: Iterable[str]) -> None:
        """Return when every id is a known ruleset.

        Raises:
            TrainingDataBuildError: Some ids are not rulesets of the corpus; the count is given.
        """
        unknown = {ruleset_id for ruleset_id in ruleset_ids if ruleset_id not in self._rulesets}
        if unknown:
            message = f"{len(unknown)} ruleset id(s) of the pairs or extras are not in the rulesets"
            raise TrainingDataBuildError(message)

    def platform(self, ruleset_id: str) -> str:
        """The platform of a known ruleset."""
        return self._rulesets[ruleset_id].platform

    def rule_type(self, ruleset_id: str, rule_id: str) -> str | None:
        """The type of a rule, or None when the ruleset has no such rule."""
        return self._rule_types.get((ruleset_id, rule_id))

    def definitions(self) -> tuple[RulesetDefinition, ...]:
        """The rulesets as the models read them, in the order they were given."""
        return tuple(
            RulesetDefinition(
                ruleset_id=ruleset.ruleset_id,
                rules=tuple(
                    RuleEntry(
                        rule_id=rule.rule_id,
                        item=RuleItem(text=rule.text, scope=rule.scope, exceptions=rule.exceptions),
                    )
                    for rule in ruleset.rules
                ),
            )
            for ruleset in self._rulesets.values()
        )
