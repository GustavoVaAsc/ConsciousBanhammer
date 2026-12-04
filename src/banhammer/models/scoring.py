"""Scoring many messages with a model: batches in length order, results in message order."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from banhammer.models.batching import LengthGroupedBatcher, PaddingCollator
from banhammer.models.constants import SEVERITY_COUNT, VERDICT_COUNT
from banhammer.models.records import EncodedMessage
from banhammer.models.trainable_model import TrainableModel


@dataclass(frozen=True)
class CollectedScores:
    """The scores of a list of messages, in the order of the list, as ordinary CPU tensors.

    `verdict_logits` and `severity_log_probabilities` have shape `(n, 4)` in float32.
    `citation_slots[i]` is the position, among the rules of its ruleset, of the item cited for
    message `i`; it is `None` for the flat baseline, which cites nothing.
    """

    verdict_logits: Tensor
    severity_log_probabilities: Tensor
    citation_slots: Tensor | None


class ScoreCollector:
    """Runs a model over encoded messages and gathers `MessageScores` into one `CollectedScores`.

    The forward pass runs under autocast in the dtype of training and under inference mode (the
    model's own `scores`). The batches are the length-grouped ones of D25, without shuffling, so
    the cost is that of the longest inputs only; the results are put back in message order and
    moved to the CPU as ordinary tensors, which autograd can use: temperature scaling fits on them.
    The model is put in evaluation mode for the pass and its previous mode is restored.
    """

    def __init__(
        self,
        batcher: LengthGroupedBatcher,
        collator: PaddingCollator,
        device: torch.device,
        autocast_dtype: torch.dtype,
    ) -> None:
        """Take the batcher, the collator, the device and the dtype of the forward pass."""
        self._batcher = batcher
        self._collator = collator
        self._device = device
        self._autocast_dtype = autocast_dtype

    def collect(self, model: TrainableModel, messages: Sequence[EncodedMessage]) -> CollectedScores:
        """The scores of `messages` under `model`, in the order of `messages`."""
        verdict_logits = torch.empty(len(messages), VERDICT_COUNT)
        severity = torch.empty(len(messages), SEVERITY_COUNT)
        slots: Tensor | None = None
        was_training = model.training
        model.eval()
        try:
            for indices in self._batcher.batches(messages):
                batch = self._collator.collate([messages[index] for index in indices])
                batch = batch.to(self._device)
                with torch.autocast(device_type=self._device.type, dtype=self._autocast_dtype):
                    scores = model.scores(batch)
                order = torch.tensor(indices)
                verdict_logits[order] = scores.verdict_logits.cpu()
                severity[order] = scores.severity_log_probabilities.cpu()
                if scores.citation_rows is not None:
                    if slots is None:
                        slots = torch.zeros(len(messages), dtype=torch.long)
                    slots[order] = batch.item_slot[scores.citation_rows].cpu()
        finally:
            model.train(was_training)
        return CollectedScores(verdict_logits, severity, slots)
