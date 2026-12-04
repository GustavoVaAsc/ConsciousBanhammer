"""The text blocks of the Stage-1 prompt: the ruleset, the worked examples and the pair.

Functional module: stateless renderers from records to prompt text.

Rule texts and examples are curated and shown as they are. A message, a parent or a list of ids
reaches the prompt as JSON, so quotes and line breaks inside it are escaped and the text cannot
end its own quotation or add a line of the template. The characters `<`, `>` and `|` are written
as JSON unicode escapes, so no chat-template special token such as `<|im_end|>` survives in an
untrusted value, and the text still reads back unchanged with `json.loads`.
"""

import json
from collections.abc import Collection, Sequence

from banhammer.labeling.constants import (
    TEMPLATE_SPECIAL_CHARACTERS,
    VERDICT_EXAMPLES_HEADER,
    VERDICT_RULESET_HEADER,
    VERDICT_SYSTEM_TEMPLATE,
    VERDICT_USER_TEMPLATE,
)
from banhammer.labeling.verdict_examples import FewShotExample
from banhammer.rules import RuleRecord, Ruleset

TEMPLATE_SPECIAL_ESCAPES = {
    ord(character): f"\\u{ord(character):04x}" for character in TEMPLATE_SPECIAL_CHARACTERS
}
DISCRETION_NOTE = "  This rule needs discretion."
CRISIS_NOTE = "  This is a crisis rule: the author needs help, not a sanction."


def render_system(rubric: str, examples: Sequence[FewShotExample], ruleset_block: str) -> str:
    """The system turn: the rubric, the worked examples, then the ruleset (D17 prefix order)."""
    shown = "\n\n".join(
        render_example(number, example) for number, example in enumerate(examples, start=1)
    )
    return VERDICT_SYSTEM_TEMPLATE.format(
        rubric=rubric, examples=f"{VERDICT_EXAMPLES_HEADER}\n\n{shown}", ruleset=ruleset_block
    )


def render_example(number: int, example: FewShotExample) -> str:
    """One worked example with its answer, written as the judge is to write it."""
    return "\n".join(
        (
            f"Example {number}",
            f"Rule {example.rule_id}: {example.rule_text}",
            f"Parent message: {_json(example.parent)}",
            f"Target message: {_json(example.message)}",
            f"Answer: {example.answer.model_dump_json()}",
        )
    )


def render_ruleset(ruleset: Ruleset, crisis_rule_ids: Collection[str]) -> str:
    """The ruleset block: the community, then each rule with its scope, exceptions and flags."""
    lines = [
        VERDICT_RULESET_HEADER,
        f"Community: {ruleset.ruleset_id} ({ruleset.platform}, {ruleset.language.value})",
    ]
    for rule in ruleset.rules:
        lines.extend(_rule_lines(rule, crisis=rule.rule_id in crisis_rule_ids))
    return "\n".join(lines)


def render_user(order: Sequence[str], parent: str | None, message: str) -> str:
    """The user turn: the rule ids in this pair's order, the parent and the target."""
    return VERDICT_USER_TEMPLATE.format(
        order=_json(list(order)), parent=_json(parent), message=_json(message)
    )


def _rule_lines(rule: RuleRecord, *, crisis: bool) -> list[str]:
    lines = [f"Rule {rule.rule_id}: {rule.text}"]
    if rule.scope:
        lines.append(f"  Scope: {rule.scope}")
    if rule.exceptions:
        lines.append(f"  Exceptions: {rule.exceptions}")
    if rule.sanction_hint:
        lines.append(f"  Sanction: {rule.sanction_hint}")
    if rule.discretion_flag:
        lines.append(DISCRETION_NOTE)
    if crisis:
        lines.append(CRISIS_NOTE)
    return lines


def _json(value: object) -> str:
    encoded = json.dumps(value, ensure_ascii=False)
    return encoded.translate(TEMPLATE_SPECIAL_ESCAPES)
