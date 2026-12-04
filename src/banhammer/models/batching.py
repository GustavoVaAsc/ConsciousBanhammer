"""Length-grouped batches and dynamic padding that keep the items of a message together (D25)."""

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import Tensor

from banhammer.models.errors import InvalidBatchError
from banhammer.models.records import EncodedMessage
from banhammer.models.settings import BatchingSettings


@dataclass(frozen=True)
class BatchTargets:
    """The labels of a batch: `violations` and `severities` per row, `verdicts` per message.

    `message_weights` holds the weight of each message and `row_weights` that of the message each
    row belongs to.
    """

    violations: Tensor
    severities: Tensor
    verdicts: Tensor
    message_weights: Tensor
    row_weights: Tensor

    def to(self, device: torch.device) -> "BatchTargets":
        """The same targets on `device`."""
        return BatchTargets(
            self.violations.to(device),
            self.severities.to(device),
            self.verdicts.to(device),
            self.message_weights.to(device),
            self.row_weights.to(device),
        )


@dataclass(frozen=True)
class ModelBatch:
    """Rows of padded token ids, one row per (message, item), and where each row belongs.

    `message_index[r]` is the message of row `r` and `item_slot[r]` is the position of the row
    among the items of its message, so the model can lay the rows out as `(messages, max_items)`
    for the max pooling. `targets` is `None` at inference.
    """

    input_ids: Tensor
    attention_mask: Tensor
    message_index: Tensor
    item_slot: Tensor
    message_count: int
    max_items: int
    targets: BatchTargets | None

    def to(self, device: torch.device) -> "ModelBatch":
        """The same batch on `device`."""
        return replace(
            self,
            input_ids=self.input_ids.to(device),
            attention_mask=self.attention_mask.to(device),
            message_index=self.message_index.to(device),
            item_slot=self.item_slot.to(device),
            targets=None if self.targets is None else self.targets.to(device),
        )


class PaddingCollator:
    """Pads the rows of a batch to the longest of them, not to a fixed length (D25)."""

    def __init__(self, pad_token_id: int) -> None:
        """Take the id the tokenizer pads with."""
        self._pad_token_id = pad_token_id

    def collate(self, messages: Sequence[EncodedMessage]) -> ModelBatch:
        """Stack the items of `messages` into one batch, rows in message order.

        Raises:
            InvalidBatchError: There are no messages, or only some of them have labels.
        """
        if not messages:
            message = "cannot collate an empty batch"
            raise InvalidBatchError(message)
        rows = [ids for encoded in messages for ids in encoded.item_ids]
        counts = [len(encoded.item_ids) for encoded in messages]
        width = max(len(ids) for ids in rows)
        input_ids = torch.full((len(rows), width), self._pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros(len(rows), width, dtype=torch.long)
        for row, ids in enumerate(rows):
            input_ids[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            attention_mask[row, : len(ids)] = 1
        return ModelBatch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            message_index=torch.repeat_interleave(
                torch.arange(len(messages)), torch.tensor(counts)
            ),
            item_slot=torch.cat([torch.arange(count) for count in counts]),
            message_count=len(messages),
            max_items=max(counts),
            targets=self._targets(messages),
        )

    @staticmethod
    def _targets(messages: Sequence[EncodedMessage]) -> BatchTargets | None:
        labels = [encoded.labels for encoded in messages]
        if all(label is None for label in labels):
            return None
        if any(label is None for label in labels):
            message = "a batch must have labels for all of its messages or for none"
            raise InvalidBatchError(message)
        known = [label for label in labels if label is not None]
        message_weights = torch.tensor([label.weight for label in known])
        return BatchTargets(
            violations=torch.tensor([float(flag) for label in known for flag in label.violations]),
            severities=torch.tensor(
                [severity for label in known for severity in label.severities], dtype=torch.long
            ),
            verdicts=torch.tensor([label.verdict.ordinal for label in known], dtype=torch.long),
            message_weights=message_weights,
            row_weights=torch.repeat_interleave(
                message_weights, torch.tensor([len(label.violations) for label in known])
            ),
        )


class LengthGroupedBatcher:
    """Groups messages of similar length into batches, never splitting a message's items.

    Messages are ordered by their longest item, longest first (ties keep their order), and
    filled into batches of at most `max_rows` rows; a message with more items than that gets a
    batch of its own. Without a generator the whole list is ordered at once. With a generator
    (training) the messages are shuffled, cut into chunks of `chunk_factor * max_rows` messages,
    each chunk is grouped on its own, and the batches are shuffled, so the composition of the
    batches changes with the seed.
    """

    def __init__(self, settings: BatchingSettings) -> None:
        """Take the row limit and the chunk factor."""
        self._settings = settings

    def batches(
        self, messages: Sequence[EncodedMessage], rng: np.random.Generator | None = None
    ) -> list[list[int]]:
        """Indices into `messages`, grouped into batches."""
        order = rng.permutation(len(messages)) if rng is not None else np.arange(len(messages))
        chunk = (
            self._settings.chunk_factor * self._settings.max_rows
            if rng is not None
            else max(len(messages), 1)
        )
        batches = [
            batch
            for start in range(0, len(messages), chunk)
            for batch in self._fill(
                messages, self._longest_first(messages, order[start : start + chunk])
            )
        ]
        if rng is not None:
            batches = [batches[position] for position in rng.permutation(len(batches))]
        return batches

    @staticmethod
    def _longest_first(messages: Sequence[EncodedMessage], indices: np.ndarray) -> list[int]:
        longest = np.array([max(len(ids) for ids in messages[index].item_ids) for index in indices])
        return [int(indices[position]) for position in np.argsort(-longest, kind="stable")]

    def _fill(self, messages: Sequence[EncodedMessage], order: list[int]) -> list[list[int]]:
        batches: list[list[int]] = []
        rows = 0
        for index in order:
            size = len(messages[index].item_ids)
            if batches and rows + size <= self._settings.max_rows:
                batches[-1].append(index)
                rows += size
            else:
                batches.append([index])
                rows = size
        return batches
