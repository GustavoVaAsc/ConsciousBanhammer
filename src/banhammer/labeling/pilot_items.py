"""Builds the items the annotator sees from a pair and the rules of its ruleset."""

from banhammer.labeling.constants import (
    INVOCATION_COLUMN,
    PAIR_ID_COLUMN,
    PARENT_TEXT_COLUMN,
    RULESET_ID_COLUMN,
    TEXT_COLUMN,
)
from banhammer.labeling.errors import Stage1InputError
from banhammer.labeling.pilot_records import PilotItem, PilotRule
from banhammer.rules import RuleCorpus, Ruleset


class PilotItemBuilder:
    """Turns a row of the pair items into a `PilotItem`: the pair, its ruleset, parent and target.

    The pilot export and the owner's dev export show the annotator the same thing, so both build
    their items here. Nothing the judge said is in an item.
    """

    def __init__(self, corpus: RuleCorpus) -> None:
        """Take the corpus that holds the rules of every ruleset."""
        self._rulesets = {ruleset.ruleset_id: ruleset for ruleset in corpus.rulesets}

    def build(self, record: dict[str, object]) -> PilotItem:
        """The item of one row of the pair items.

        Raises:
            Stage1InputError: The row names a ruleset that is not in the corpus.
        """
        ruleset = self._ruleset(str(record[RULESET_ID_COLUMN]))
        return PilotItem(
            pair_id=str(record[PAIR_ID_COLUMN]),
            ruleset_id=ruleset.ruleset_id,
            rules=tuple(
                PilotRule(
                    rule_id=rule.rule_id,
                    text=rule.text,
                    scope=rule.scope,
                    exceptions=rule.exceptions,
                    sanction_hint=rule.sanction_hint,
                    discretion_flag=rule.discretion_flag,
                )
                for rule in ruleset.rules
            ),
            parent=None if record[PARENT_TEXT_COLUMN] is None else str(record[PARENT_TEXT_COLUMN]),
            message=str(record[TEXT_COLUMN]),
            invocation=_optional_text(record.get(INVOCATION_COLUMN)),
        )

    def _ruleset(self, ruleset_id: str) -> Ruleset:
        try:
            return self._rulesets[ruleset_id]
        except KeyError:
            message = "a drawn pair names a ruleset that is not in the corpus"
            raise Stage1InputError(message) from None


def _optional_text(value: object) -> str | None:
    return None if value is None else str(value)
