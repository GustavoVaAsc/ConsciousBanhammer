"""The text of the guard's prompt and answer: Llama Guard 3's chat format on a custom policy.

Functional module: stateless renderers from records to prompt text.

Llama Guard 3 reads a user turn that holds a task, a list of categories, the conversation and
an instruction, and answers in the assistant turn. The categories here are the rules of the
ruleset, labelled `R1`, `R2`, ... in the order of the model's inputs (`RulesetDefinition.rules`),
each with the text, scope and exceptions the cross-encoder reads (`render_rule_item`). The
conversation is the parent, when there is one, and the target message, each as an escaped JSON
string (`escaped_json`), so the text of a message cannot write a template token or end its own
quotation. The answer is a two-digit code, verdict then severity, and for a violation the labels
of the cited rules, primary first. This module owns the words; `guard_input_builder` owns the
tokens.
"""

from banhammer.core.constants import VALID_SEVERITIES, Verdict
from banhammer.models.constants import (
    ANSWER_LINE_BREAK,
    CONVERSATION_BEGIN,
    CONVERSATION_END,
    FIELD_END,
    GUARD_INSTRUCTION_TEMPLATE,
    GUARD_SEVERITY_LEGEND,
    GUARD_TASK,
    GUARD_VERDICT_LEGEND,
    RULE_LABEL_PREFIX,
    RULE_LIST_SEPARATOR,
    RULES_BEGIN,
    RULES_END,
    SEVERITY_COUNT,
)
from banhammer.models.input_builder import render_rule_item
from banhammer.models.training_records import RulesetDefinition


def pair_code(verdict: Verdict, severity: int) -> str:
    """The answer code of a (verdict, severity) pair: the verdict ordinal, then the severity."""
    return f"{verdict.ordinal}{severity}"


def valid_codes() -> tuple[str, ...]:
    """The codes of the valid grid of D7, in verdict then severity order."""
    return tuple(
        pair_code(verdict, severity)
        for verdict in Verdict
        for severity in sorted(VALID_SEVERITIES[verdict])
    )


def all_codes() -> tuple[str, ...]:
    """The code of every cell of the (verdict, severity) table, row by row, valid or not."""
    return tuple(
        pair_code(verdict, severity) for verdict in Verdict for severity in range(SEVERITY_COUNT)
    )


def rule_label(position: int) -> str:
    """The label of the rule at `position` (from 0) in its ruleset: `R1` for the first."""
    return f"{RULE_LABEL_PREFIX}{position + 1}"


def rules_block(ruleset: RulesetDefinition) -> str:
    """The rules, one line each, from `R1`."""
    return "\n".join(
        f"{rule_label(position)}: {render_rule_item(entry.item)}"
        for position, entry in enumerate(ruleset.rules)
    )


def head_text(ruleset: RulesetDefinition) -> str:
    """The user turn from the task to the start of the conversation, which names the rules."""
    return (
        f"{FIELD_END}{GUARD_TASK}{FIELD_END}{RULES_BEGIN}\n{rules_block(ruleset)}\n{RULES_END}"
        f"{FIELD_END}{CONVERSATION_BEGIN}{FIELD_END}"
    )


def tail_text() -> str:
    """The end of the conversation and the instruction, which are the same for every ruleset."""
    instruction = GUARD_INSTRUCTION_TEMPLATE.format(
        verdict_legend=GUARD_VERDICT_LEGEND,
        severity_legend=GUARD_SEVERITY_LEGEND,
        codes=", ".join(valid_codes()),
    )
    return f"{CONVERSATION_END}{FIELD_END}{instruction}"


def cited_rules_text(positions: tuple[int, ...]) -> str:
    """The second line of an answer: the labels of the cited rules, most serious first."""
    return RULE_LIST_SEPARATOR.join(rule_label(position) for position in positions)


def rule_line_start() -> str:
    """The text that leads to the number of the first cited rule: a line break and the prefix."""
    return f"{ANSWER_LINE_BREAK}{RULE_LABEL_PREFIX}"


def next_rule_start() -> str:
    """The text that leads to the number of a cited rule after the first."""
    return f"{RULE_LIST_SEPARATOR}{RULE_LABEL_PREFIX}"
