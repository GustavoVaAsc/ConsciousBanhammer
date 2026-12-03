"""The `policy` section of `params.yaml`: the standard ladder, hint phrases and crisis rules."""

from typing import Annotated

from pydantic import Field, StringConstraints, field_validator

from banhammer.core.sanctions import Sanction, SanctionLadderSpec
from banhammer.core.settings import SettingsModel
from banhammer.core.text import clip
from banhammer.policy.hints import SanctionHintReader

RuleIdText = Annotated[str, StringConstraints(min_length=1)]


class PolicySettings(SettingsModel):
    """The `policy` section of `params.yaml`.

    `ladder` is the standard sanction ladder, used by every ruleset that brings none of its own
    (D41). `hint_actions` maps the phrases a rule's `sanction_hint` may use, in the normal form
    of `SanctionHintReader.normalize`, to the sanction they state. `crisis_rule_ids` are the rules
    that cover a person in distress and are never answered with a sanction (D40); a rule is a
    crisis rule only by being listed here, because the rule schema has no field for it.
    """

    ladder: SanctionLadderSpec
    hint_actions: dict[str, Sanction]
    crisis_rule_ids: Annotated[tuple[RuleIdText, ...], Field(min_length=1)]

    @field_validator("hint_actions")
    @classmethod
    def _hints_are_normalised_phrases_of_sanctions(
        cls, hint_actions: dict[str, Sanction]
    ) -> dict[str, Sanction]:
        for phrase, sanction in hint_actions.items():
            if not phrase or phrase != SanctionHintReader.normalize(phrase):
                message = f"hint phrase {clip(phrase)} must be lowercase with single spaces"
                raise ValueError(message)
            if not sanction.is_sanction:
                message = f"hint phrase {clip(phrase)} must map to a timeout or a ban"
                raise ValueError(message)
        return hint_actions

    @field_validator("crisis_rule_ids")
    @classmethod
    def _crisis_rule_ids_are_distinct(cls, rule_ids: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(rule_ids)) != len(rule_ids):
            message = "crisis_rule_ids lists a rule twice"
            raise ValueError(message)
        return rule_ids
