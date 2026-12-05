"""Turning a training example into the encoded inputs and labels of a model (doc 4.5, D16)."""

from collections.abc import Mapping
from dataclasses import dataclass

from banhammer.core.constants import SEVERITY_MIN
from banhammer.core.text import clip
from banhammer.models.errors import TrainingDataError
from banhammer.models.input_builder import InputBuilder, InputCuts
from banhammer.models.records import EncodedMessage, MessageLabels
from banhammer.models.training_records import RulesetDefinition, TrainingExample


@dataclass(frozen=True)
class EncodedExample:
    """The inputs of one example with its parent and without it, both labelled.

    The two are the same object when the example has no parent or the model never sees one, so
    the context dropout of training changes nothing for them.
    """

    with_context: EncodedMessage
    without_context: EncodedMessage


class ExampleEncoder:
    """Builds the labelled inputs of an example: one per rule, or one for the flat baseline.

    Each rule of the ruleset is violated when the example cites it, and then carries the severity
    of the pair; the verdict and the loss weight are the example's. The flat baseline sees the
    message alone and has the single input of `InputBuilder.encode_flat`.
    """

    def __init__(
        self,
        builder: InputBuilder,
        rulesets: Mapping[str, RulesetDefinition],
        *,
        flat: bool,
    ) -> None:
        """Take the input builder, the rulesets by id and whether to build the flat input."""
        self._builder = builder
        self._rulesets = rulesets
        self._flat = flat

    def encode(self, example: TrainingExample) -> EncodedExample:
        """The inputs of `example`, with and without its parent.

        Raises:
            TrainingDataError: The example names a ruleset that is not known.
            InputTooLongError: A rule leaves no room for the message in the window.
        """
        ruleset = self._rulesets.get(example.ruleset_id)
        if ruleset is None:
            message = f"{clip(example.pair_id)}: unknown ruleset {clip(example.ruleset_id)}"
            raise TrainingDataError(message)
        labels = self._labels(example, ruleset)
        if self._flat:
            flat = self._builder.encode_flat(example.message, labels)
            return EncodedExample(with_context=flat, without_context=flat)
        with_context = self._labelled(self._builder.encode(example.message, ruleset.items), labels)
        if example.message.parent is None:
            return EncodedExample(with_context=with_context, without_context=with_context)
        without_context = self._labelled(
            self._builder.encode(example.message, ruleset.items, with_context=False), labels
        )
        return EncodedExample(with_context=with_context, without_context=without_context)

    def cuts(self, example: TrainingExample) -> InputCuts:
        """What the window cuts from `example`, over all the rule items of its ruleset.

        Raises:
            TrainingDataError: The example names a ruleset that is not known.
            InputTooLongError: A rule leaves no room for the message in the window.
        """
        ruleset = self._rulesets.get(example.ruleset_id)
        if ruleset is None:
            message = f"{clip(example.pair_id)}: unknown ruleset {clip(example.ruleset_id)}"
            raise TrainingDataError(message)
        return self._builder.cuts(example.message, ruleset.items, flat=self._flat)

    @staticmethod
    def _labels(example: TrainingExample, ruleset: RulesetDefinition) -> MessageLabels:
        violated = tuple(rule_id in example.rule_ids for rule_id in ruleset.rule_ids)
        return MessageLabels(
            violations=violated,
            severities=tuple(example.severity if flag else SEVERITY_MIN for flag in violated),
            verdict=example.verdict,
            weight=example.weight,
        )

    @staticmethod
    def _labelled(encoded: EncodedMessage, labels: MessageLabels) -> EncodedMessage:
        return EncodedMessage(item_ids=encoded.item_ids, labels=labels)
