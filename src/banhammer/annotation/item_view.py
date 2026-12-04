"""What the screen shows for one item, as plain text, so the Gradio edge only places it.

Functional module: a stateless transformation of an item into display text.
"""

from pydantic import BaseModel, ConfigDict

from banhammer.annotation.constants import INVOCATION_LINE, NO_PARENT_TEXT, RULE_NUMBER_START
from banhammer.annotation.label_form import LabelForm
from banhammer.core.records import HumanVerdictLabel
from banhammer.labeling import PilotItem, PilotRule


class ItemView(BaseModel):
    """One item ready to display. Texts are plain strings: the app never renders them as markup.

    `invocation_line` names the bot command cut off the message, and is null when none was.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    pair_id: str
    ruleset_id: str
    ruleset_text: str
    parent_text: str
    message_text: str
    invocation_line: str | None
    prefill: LabelForm | None


def render_item(item: PilotItem, label: HumanVerdictLabel | None) -> ItemView:
    """The view of `item`; `prefill` holds the form of `label` when the item is reopened."""
    numbered = list(enumerate(item.rules, start=RULE_NUMBER_START))
    return ItemView(
        pair_id=item.pair_id,
        ruleset_id=item.ruleset_id,
        ruleset_text="\n\n".join(_rule_text(number, rule) for number, rule in numbered),
        parent_text=NO_PARENT_TEXT if item.parent is None else item.parent,
        message_text=item.message,
        invocation_line=(
            None if item.invocation is None else INVOCATION_LINE.format(invocation=item.invocation)
        ),
        prefill=None if label is None else _form(item, label),
    )


def _rule_text(number: int, rule: PilotRule) -> str:
    lines = [f"{number}. [{rule.rule_id}] {rule.text}"]
    if rule.scope:
        lines.append(f"   Scope: {rule.scope}")
    if rule.exceptions:
        lines.append(f"   Exceptions: {rule.exceptions}")
    if rule.discretion_flag:
        lines.append("   Flagged for discretion.")
    return "\n".join(lines)


def _form(item: PilotItem, label: HumanVerdictLabel) -> LabelForm:
    numbers = [
        index
        for rule_id in label.rule_ids
        for index, rule in enumerate(item.rules, start=RULE_NUMBER_START)
        if rule.rule_id == rule_id
    ]
    return LabelForm(
        verdict=None if label.verdict is None else label.verdict.value,
        severity=label.severity,
        primary_rule=numbers[0] if numbers else None,
        other_rules=tuple(numbers[1:]),
        discretion_used=label.discretion_used,
        cannot_judge=label.skipped,
    )
