"""The text blocks of the Stage-1 prompts: the ruleset, the worked examples and the pair.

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
    HIT_SYSTEM_TEMPLATE,
    HIT_USER_TEMPLATE,
    SINGLE_SUBJECT_LABEL,
    TEMPLATE_SPECIAL_CHARACTERS,
    VERDICT_RULESET_HEADER,
    VERDICT_SYSTEM_TEMPLATE,
    VERDICT_USER_TEMPLATE,
)
from banhammer.labeling.verdict_examples import WorkedExample
from banhammer.rules import RuleRecord, Ruleset

TEMPLATE_SPECIAL_ESCAPES = {
    ord(character): f"\\u{ord(character):04x}" for character in TEMPLATE_SPECIAL_CHARACTERS
}
DISCRETION_NOTE = "  This rule needs discretion."
CRISIS_NOTE = "  This is a crisis rule: the author needs help, not a sanction."


def escaped_json(value: object) -> str:
    """`value` as JSON with no `<`, `>` or `|`, so untrusted text cannot write a special token."""
    encoded = json.dumps(value, ensure_ascii=False)
    return encoded.translate(TEMPLATE_SPECIAL_ESCAPES)


def cut_parent(parent: str | None, max_characters: int) -> str | None:
    """The last `max_characters` of `parent`, or None when there is no parent."""
    if parent is None:
        return None
    return parent[-max_characters:]


def render_example(number: int, example: WorkedExample, answer: str) -> str:
    """One worked example with its answer, written as the judge is to write it."""
    return "\n".join(
        (
            f"Example {number}",
            f"Rule {example.rule_id}: {example.rule_text}",
            f"Parent message: {escaped_json(example.parent)}",
            f"Target message: {escaped_json(example.message)}",
            f"Answer: {answer}",
        )
    )


def render_examples(header: str, shown: Sequence[str]) -> str:
    """The examples block: `header`, then the rendered examples."""
    return f"{header}\n\n" + "\n\n".join(shown)


def render_hit_system(rubric: str, examples: str) -> str:
    """The system turn of the hit detector: the rubric, then the worked examples."""
    return HIT_SYSTEM_TEMPLATE.format(rubric=rubric, examples=examples)


def render_verdict_system(rubric: str, examples: str, ruleset_block: str) -> str:
    """The system turn of the verdict step: the rubric, the examples, then the ruleset (D17)."""
    return VERDICT_SYSTEM_TEMPLATE.format(rubric=rubric, examples=examples, ruleset=ruleset_block)


def render_community(ruleset: Ruleset) -> str:
    """The community line: the ruleset id, its platform and its language, and its single subject.

    The subject is the curator's own text, shown as it is like a rule text, and only for a
    community that has one (Verdict Standard v0.2).
    """
    line = f"{ruleset.ruleset_id} ({ruleset.platform}, {ruleset.language.value})"
    if ruleset.single_subject:
        line += f"; {SINGLE_SUBJECT_LABEL}: {ruleset.single_subject}"
    return line


def render_ruleset(ruleset: Ruleset, crisis_rule_ids: Collection[str]) -> str:
    """The ruleset block: the community, then each rule with its scope, exceptions and flags."""
    lines = [VERDICT_RULESET_HEADER, f"Community: {render_community(ruleset)}"]
    lines.extend(
        render_rule(rule, crisis=rule.rule_id in crisis_rule_ids) for rule in ruleset.rules
    )
    return "\n".join(lines)


def render_rule(rule: RuleRecord, *, crisis: bool) -> str:
    """One rule with its scope, exceptions and sanction hint, and the notes that apply to it."""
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
    return "\n".join(lines)


def render_evidence_answer(evidence: str, label: str) -> str:
    """An evidence answer written as the judge is to write it: the quote, then the label.

    The quote is escaped like any other text of a message, so an example cannot write a token.
    """
    return f'{{"evidence":{escaped_json(evidence)},"verdict":{escaped_json(label)}}}'


def render_hit_user(
    community: str,
    parent: str | None,
    message: str,
    rule: str,
    template: str = HIT_USER_TEMPLATE,
) -> str:
    """The user turn of the hit detector: the community, the parent, the target, the one rule.

    `template` is the user turn of the detector's variant; it has the same four fields.
    """
    return template.format(
        community=community, parent=escaped_json(parent), message=escaped_json(message), rule=rule
    )


def render_verdict_user(hit_rule_ids: Sequence[str], parent: str | None, message: str) -> str:
    """The user turn of the verdict step: the parent, the target and the hit rules in order."""
    return VERDICT_USER_TEMPLATE.format(
        parent=escaped_json(parent),
        message=escaped_json(message),
        order=escaped_json(list(hit_rule_ids)),
    )
