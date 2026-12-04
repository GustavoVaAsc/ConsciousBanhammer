"""The inner split of a fold's training rows into training and validation rows (D42, D12)."""

from collections.abc import Hashable, Sequence
from dataclasses import dataclass

import numpy as np

from banhammer.core.constants import SYNTHETIC_CHANNEL_ID
from banhammer.models.constants import MIN_SPLIT_GROUPS
from banhammer.models.errors import InnerSplitError
from banhammer.models.settings import ValidationSplitSettings
from banhammer.models.training_records import TrainingExample


@dataclass(frozen=True)
class InnerSplit:
    """The training and validation rows, and how many rows were dropped, and why.

    `dropped` counts the rows that mixed a validation group with a training one;
    `dropped_synthetic` the synthetic rows of a validation ruleset (the reason
    `synthetic_validation_ruleset`), which are in neither side.
    """

    train: tuple[TrainingExample, ...]
    validation: tuple[TrainingExample, ...]
    dropped: int
    dropped_synthetic: int


class InnerSplitter:
    """Sets aside some rulesets and some channels and splits the rows by both, as D42 does.

    The validation rows are those of a set-aside ruleset in a set-aside channel; the training rows
    are those of neither; the rows that mix the two are dropped. No ruleset and no channel is on
    both sides, so validation sees unseen rulesets on unseen messages, like the outer test of a
    held-out ruleset, and a message never trains the model that is validated on it. Which are set
    aside is drawn from the generator, so a seed repeats the split. The shares leave at least one
    ruleset and one channel on each side.

    The rows of the synthetic channel (`SYNTHETIC_CHANNEL_ID`, the training-only examples of
    `training_data`) are never validation rows and are not a channel to set aside or count. A
    synthetic row of a ruleset that is not set aside is a training row; one of a set-aside ruleset
    is dropped (`dropped_synthetic`), so no ruleset that validates the model has synthetic rows
    that train it.
    """

    def __init__(self, settings: ValidationSplitSettings, rng: np.random.Generator) -> None:
        """Take the shares to set aside and the generator that draws them."""
        self._settings = settings
        self._rng = rng

    def split(self, examples: Sequence[TrainingExample]) -> InnerSplit:
        """Split `examples` by ruleset and by channel.

        Raises:
            InnerSplitError: There are fewer than two rulesets or two channels, or no row has a
                set-aside ruleset and a set-aside channel, or none has neither.
        """
        pool = [item for item in examples if not self._is_synthetic(item)]
        rulesets = self._set_aside(
            "ruleset", {item.ruleset_id for item in examples}, self._settings.ruleset_share
        )
        channels = self._set_aside(
            "channel",
            {item.attributes.channel_id for item in pool},
            self._settings.channel_share,
        )
        validation = tuple(
            item
            for item in pool
            if item.ruleset_id in rulesets and item.attributes.channel_id in channels
        )
        train = tuple(item for item in examples if self._trains(item, rulesets, channels))
        synthetic_dropped = sum(
            self._is_synthetic(item) and item.ruleset_id in rulesets for item in examples
        )
        if not validation or not train:
            side = "validation" if not validation else "training"
            message = f"the inner split leaves no {side} rows: {len(examples)} rows to split"
            raise InnerSplitError(message)
        return InnerSplit(
            train=train,
            validation=validation,
            dropped=len(examples) - len(train) - len(validation) - synthetic_dropped,
            dropped_synthetic=synthetic_dropped,
        )

    @classmethod
    def _trains(
        cls, item: TrainingExample, rulesets: frozenset[str], channels: frozenset[str]
    ) -> bool:
        if cls._is_synthetic(item):
            return item.ruleset_id not in rulesets
        return item.ruleset_id not in rulesets and item.attributes.channel_id not in channels

    @staticmethod
    def _is_synthetic(item: TrainingExample) -> bool:
        return item.attributes.channel_id == SYNTHETIC_CHANNEL_ID

    def _set_aside[KeyT: Hashable](
        self, kind: str, keys: set[KeyT], share: float
    ) -> frozenset[KeyT]:
        if len(keys) < MIN_SPLIT_GROUPS:
            message = f"the inner split needs at least {MIN_SPLIT_GROUPS} {kind}s, got {len(keys)}"
            raise InnerSplitError(message)
        ordered = sorted(keys, key=str)
        count = min(max(round(share * len(ordered)), 1), len(ordered) - 1)
        chosen = self._rng.choice(len(ordered), size=count, replace=False)
        return frozenset(ordered[int(position)] for position in chosen)
