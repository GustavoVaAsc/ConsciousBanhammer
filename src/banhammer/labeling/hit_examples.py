"""The few-shot examples of the hit detector, derived from the approved verdict examples.

Functional module: a stateless derivation of binary examples from the worked examples.

Each approved example gives one binary example under its own rule: yes when its verdict is a
violation, no when it is V0. A hard negative is the message of a violation example put under the
rule of another example, where it breaks nothing; the pairs are a fixed fact
(`HIT_HARD_NEGATIVES`) and follow their positive example, so the judge sees the same message
break one rule and not another. The detector sees mostly messages that break nothing, so at
least half of the examples are no.
"""

from collections import Counter
from collections.abc import Sequence

from banhammer.core.constants import Verdict
from banhammer.labeling.constants import HitLabel
from banhammer.labeling.errors import VerdictExamplesError
from banhammer.labeling.hit_answer import HitAnswer
from banhammer.labeling.verdict_examples import FewShotExample, WorkedExample


class HitExample(WorkedExample):
    """One binary example: a rule, an optional parent, a message and the answer to give.

    Every text is that of an approved synthetic example, none comes from the message pool.
    """

    answer: HitAnswer


def derive_hit_examples(
    examples: Sequence[FewShotExample], hard_negatives: Sequence[tuple[str, str]]
) -> tuple[HitExample, ...]:
    """The binary examples of `examples`, with the hard negatives of `hard_negatives`.

    `hard_negatives` are pairs of the rule id of a violation example, whose message is used, and
    the rule id of any example, whose rule the message is put under.

    Raises:
        VerdictExamplesError: A hard negative names a rule that no example has, a message that is
            not that of exactly one violation example, or the rule of its own message; or fewer
            than half of the derived examples are no.
    """
    rule_texts = {example.rule_id: example.rule_text for example in reversed(examples)}
    violations = Counter(
        example.rule_id for example in examples if example.answer.verdict is not Verdict.V0
    )
    negatives: dict[str, list[str]] = {}
    for message_rule_id, under_rule_id in hard_negatives:
        if violations[message_rule_id] != 1 or under_rule_id not in rule_texts:
            message = f"hard negative {message_rule_id!r} under {under_rule_id!r} fits no example"
            raise VerdictExamplesError(message)
        if message_rule_id == under_rule_id:
            message = f"hard negative {message_rule_id!r} is under the rule of its own message"
            raise VerdictExamplesError(message)
        negatives.setdefault(message_rule_id, []).append(under_rule_id)
    derived: list[HitExample] = []
    for example in examples:
        label = HitLabel.NO if example.answer.verdict is Verdict.V0 else HitLabel.YES
        derived.append(_hit_example(example, example.rule_id, example.rule_text, label))
        derived.extend(
            _hit_example(example, under, rule_texts[under], HitLabel.NO)
            for under in negatives.get(example.rule_id, ())
            if label is HitLabel.YES
        )
    _require_at_least_half_no(derived)
    return tuple(derived)


def _hit_example(
    example: FewShotExample, rule_id: str, rule_text: str, label: HitLabel
) -> HitExample:
    return HitExample(
        rule_id=rule_id,
        rule_text=rule_text,
        parent=example.parent,
        message=example.message,
        answer=HitAnswer(verdict=label),
    )


def _require_at_least_half_no(derived: Sequence[HitExample]) -> None:
    no = sum(item.answer.verdict is HitLabel.NO for item in derived)
    if no * 2 < len(derived):
        message = f"{no} of {len(derived)} hit examples are no; at least half must be"
        raise VerdictExamplesError(message)
