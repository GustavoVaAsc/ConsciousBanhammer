"""Turns the synthetic examples the panel kept into extra examples of the training data.

Functional module: one stateless conversion of records.
"""

from collections.abc import Iterable

from banhammer.labeling import SyntheticExample
from banhammer.models import MessageText
from banhammer.training_data.records import ExtraExample


def extras_of(kept: Iterable[SyntheticExample]) -> tuple[ExtraExample, ...]:
    """The extra examples of `kept`, in order.

    An extra example takes the label the example was written for (its target verdict and
    severity) and cites its one rule; the severity of the panel's models is never used. The
    parent of an example, when it has one, is carried as the parent of its message.
    """
    return tuple(
        ExtraExample(
            example_id=example.example_id,
            ruleset_id=example.ruleset_id,
            language=example.language,
            message=MessageText(text=example.message, parent=example.parent),
            verdict=example.target_verdict,
            severity=example.target_severity,
            rule_ids=(example.rule_id,),
        )
        for example in kept
    )
