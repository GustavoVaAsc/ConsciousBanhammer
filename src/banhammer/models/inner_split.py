"""The inner split of a fold's training rows into training and validation rows (D42, D12)."""

from collections.abc import Sequence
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

    `dropped` counts the rows of a training ruleset whose message is in a validation row;
    `dropped_synthetic` the synthetic rows of a validation ruleset (the reason
    `synthetic_validation_ruleset`), which are in neither side.
    """

    train: tuple[TrainingExample, ...]
    validation: tuple[TrainingExample, ...]
    dropped: int
    dropped_synthetic: int


class InnerSplitter:
    """Sets aside some rulesets as validation and trains on the other rulesets' other messages.

    The validation rows are all the rows of a set-aside ruleset, so validation sees unseen
    rulesets, like the outer test of a held-out ruleset. The training rows are those of the other
    rulesets whose message is in no validation row; the rest are dropped, so a message never
    trains the model that is validated on it. A message is its text plus its parent, with no
    normalisation: the same text under another parent is not an overlap. A channel may be on both
    sides, so the validation score is somewhat optimistic. Which rulesets are set aside is drawn
    from the generator, so a seed repeats the split. The share leaves at least one ruleset on
    each side.

    The rows of the synthetic channel (`SYNTHETIC_CHANNEL_ID`, the training-only examples of
    `training_data`) are never validation rows. A synthetic row of a ruleset that is not set aside
    is a training row; one of a set-aside ruleset is dropped (`dropped_synthetic`), so no ruleset
    that validates the model has synthetic rows that train it.
    """

    def __init__(self, settings: ValidationSplitSettings, rng: np.random.Generator) -> None:
        """Take the share to set aside and the generator that draws it."""
        self._settings = settings
        self._rng = rng

    def split(self, examples: Sequence[TrainingExample]) -> InnerSplit:
        """Split `examples` by ruleset, then drop the training rows of a validation message.

        Raises:
            InnerSplitError: There are fewer than two rulesets, or the split leaves no training
                or no validation row.
        """
        rulesets = self._set_aside({item.ruleset_id for item in examples})
        validation = tuple(
            item
            for item in examples
            if item.ruleset_id in rulesets and not self._is_synthetic(item)
        )
        messages = {self._message(item) for item in validation}
        candidates = [item for item in examples if item.ruleset_id not in rulesets]
        train = tuple(item for item in candidates if self._message(item) not in messages)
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
            dropped=len(candidates) - len(train),
            dropped_synthetic=synthetic_dropped,
        )

    @staticmethod
    def _message(item: TrainingExample) -> tuple[str, str | None]:
        return (item.message.text, item.message.parent)

    @staticmethod
    def _is_synthetic(item: TrainingExample) -> bool:
        return item.attributes.channel_id == SYNTHETIC_CHANNEL_ID

    def _set_aside(self, keys: set[str]) -> frozenset[str]:
        if len(keys) < MIN_SPLIT_GROUPS:
            message = f"the inner split needs at least {MIN_SPLIT_GROUPS} rulesets, got {len(keys)}"
            raise InnerSplitError(message)
        ordered = sorted(keys)
        count = min(max(round(self._settings.ruleset_share * len(ordered)), 1), len(ordered) - 1)
        chosen = self._rng.choice(len(ordered), size=count, replace=False)
        return frozenset(ordered[int(position)] for position in chosen)
