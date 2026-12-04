"""Synthetic training data shaped like the real data: ruleset cross-validation in long format.

The label of a message follows the trigger words of the rules it contains, so a model can learn
it. It is for tests and for the synthetic cycle, never for a result.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from pydantic import Field

from banhammer.core.constants import Language, Verdict
from banhammer.models.constants import ExampleRole
from banhammer.models.errors import TrainingDataError
from banhammer.models.records import MessageText, ModelsRecord, RuleItem
from banhammer.models.training_records import (
    EvaluationAttributes,
    RuleEntry,
    RulesetDefinition,
    TrainingData,
    TrainingExample,
)

FILLER_WORDS_MIN = 3
FILLER_WORDS_MAX = 6
TWO_RULE_SHARE = 0.2
PARENT_SHARE = 0.3
PARENT_WORDS = 3
VERDICT_OF_HITS = {0: Verdict.V0, 1: Verdict.V1, 2: Verdict.V2}


class SyntheticSpec(ModelsRecord):
    """The size of a synthetic study; every field has a default that suits a small test.

    `positive_share` of the messages hold a trigger word, and a negative message is kept with
    probability `negative_inclusion`, which is then its inclusion probability (1 keeps all).
    """

    n_folds: int = Field(default=3, ge=2)
    n_rulesets: int = Field(default=6, ge=2)
    rules_per_ruleset: int = Field(default=3, ge=2)
    n_channels: int = Field(default=9, ge=2)
    messages_per_ruleset: int = Field(default=24, ge=1)
    positive_share: float = Field(default=0.5, gt=0, lt=1)
    negative_inclusion: float = Field(default=1.0, gt=0, le=1)


@dataclass(frozen=True)
class _Message:
    pair_id: str
    ruleset: RulesetDefinition
    ruleset_fold: int
    channel: int
    cited: tuple[str, ...]
    text: str
    parent: str | None


class SyntheticTrainingData:
    """Builds `TrainingData` from a vocabulary and a generator, in the long format of D42.

    Rulesets and channels are dealt to folds round-robin. A (ruleset, message) pair is a test row
    in the fold of its channel, with `ruleset_heldout` when that fold also holds the ruleset out,
    and a train row in every other fold that does not hold the ruleset out. Each rule's text is a
    trigger word, distinct across the whole study; a message that holds it violates the rule: one
    hit is V1 with severity 1, two hits are V2 with severity 2. The vocabulary lists the trigger
    words first and the filler words after them.
    """

    def __init__(self, vocabulary: Sequence[str], rng: np.random.Generator) -> None:
        """Take the words to draw from and the generator that draws them."""
        self._vocabulary = tuple(vocabulary)
        self._rng = rng

    def build(self, spec: SyntheticSpec) -> TrainingData:
        """The synthetic study of `spec`.

        Raises:
            TrainingDataError: The vocabulary cannot give every rule its own trigger word and
                leave filler words.
        """
        triggers = spec.n_rulesets * spec.rules_per_ruleset
        if len(self._vocabulary) < triggers + FILLER_WORDS_MAX:
            message = f"the vocabulary has too few words for {triggers} trigger words"
            raise TrainingDataError(message)
        rulesets = tuple(self._ruleset(index, spec) for index in range(spec.n_rulesets))
        examples = tuple(
            row
            for index, ruleset in enumerate(rulesets)
            for message in self._messages(index, ruleset, spec)
            for row in self._rows(message, spec)
        )
        return TrainingData(rulesets=rulesets, examples=examples)

    def _ruleset(self, index: int, spec: SyntheticSpec) -> RulesetDefinition:
        first = index * spec.rules_per_ruleset
        return RulesetDefinition(
            ruleset_id=f"rs{index}",
            rules=tuple(
                RuleEntry(
                    rule_id=f"rs{index}-r{offset}",
                    item=RuleItem(text=self._vocabulary[first + offset]),
                )
                for offset in range(spec.rules_per_ruleset)
            ),
        )

    def _messages(
        self, index: int, ruleset: RulesetDefinition, spec: SyntheticSpec
    ) -> list[_Message]:
        messages: list[_Message] = []
        for number in range(spec.messages_per_ruleset):
            channel = int(self._rng.integers(spec.n_channels))
            cited, text = self._content(ruleset, spec)
            if cited or self._rng.random() < spec.negative_inclusion:
                messages.append(
                    _Message(
                        pair_id=f"{ruleset.ruleset_id}-m{number}",
                        ruleset=ruleset,
                        ruleset_fold=index % spec.n_folds + 1,
                        channel=channel,
                        cited=cited,
                        text=text,
                        parent=self._parent() if self._rng.random() < PARENT_SHARE else None,
                    )
                )
        return messages

    def _content(
        self, ruleset: RulesetDefinition, spec: SyntheticSpec
    ) -> tuple[tuple[str, ...], str]:
        filler = self._vocabulary[spec.n_rulesets * spec.rules_per_ruleset :]
        words = [
            filler[int(self._rng.integers(len(filler)))]
            for _ in range(int(self._rng.integers(FILLER_WORDS_MIN, FILLER_WORDS_MAX + 1)))
        ]
        if self._rng.random() >= spec.positive_share:
            return (), " ".join(words)
        hits = 2 if self._rng.random() < TWO_RULE_SHARE else 1
        chosen = [int(position) for position in self._rng.choice(len(ruleset.rules), hits, False)]
        for position in chosen:
            words.insert(int(self._rng.integers(len(words) + 1)), ruleset.rules[position].item.text)
        return tuple(ruleset.rules[position].rule_id for position in chosen), " ".join(words)

    @staticmethod
    def _rows(message: _Message, spec: SyntheticSpec) -> list[TrainingExample]:
        channel_fold = message.channel % spec.n_folds + 1
        rows = []
        for fold in range(1, spec.n_folds + 1):
            if channel_fold == fold:
                role = ExampleRole.TEST
            elif message.ruleset_fold != fold:
                role = ExampleRole.TRAIN
            else:
                continue
            rows.append(
                TrainingExample(
                    pair_id=message.pair_id,
                    ruleset_id=message.ruleset.ruleset_id,
                    fold=fold,
                    role=role,
                    ruleset_heldout=role is ExampleRole.TEST and message.ruleset_fold == fold,
                    message=MessageText(text=message.text, parent=message.parent),
                    verdict=VERDICT_OF_HITS[len(message.cited)],
                    severity=len(message.cited),
                    rule_ids=message.cited,
                    inclusion_probability=1.0 if message.cited else spec.negative_inclusion,
                    attributes=EvaluationAttributes(
                        channel_id=f"c{message.channel}", language=Language.EN, platform="synthetic"
                    ),
                )
            )
        return rows

    def _parent(self) -> str:
        return " ".join(
            self._vocabulary[int(self._rng.integers(len(self._vocabulary)))]
            for _ in range(PARENT_WORDS)
        )
