"""Left-padded batches of token sequences for a decoder, grouped by length (D25)."""

from collections.abc import Sequence
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from banhammer.models.constants import IGNORE_INDEX
from banhammer.models.errors import InvalidBatchError
from banhammer.models.records import EncodedMessage


@dataclass(frozen=True)
class GuardBatch:
    """Rows of left-padded ids, so the last position of every row is its last real token.

    `position_ids` count the real tokens of each row from 0, so a row's positions do not depend on
    how much padding it got. `targets` (training only) are the answer tokens of each row, right
    aligned and filled with `IGNORE_INDEX` on the left, shape `(rows, longest answer)`; only the
    last `longest answer + 1` positions need logits, which is `keep`: the logits of the whole
    sequence, 128,000 values per position, are never computed. `weights` are those of the rows.
    """

    input_ids: Tensor
    attention_mask: Tensor
    position_ids: Tensor
    targets: Tensor | None
    weights: Tensor | None

    @property
    def keep(self) -> int:
        """How many of the last positions the model must give logits for."""
        return 1 if self.targets is None else self.targets.shape[1] + 1

    @property
    def token_count(self) -> int:
        """The real (non-padding) tokens of the batch."""
        return int(self.attention_mask.sum().item())

    def to(self, device: torch.device) -> "GuardBatch":
        """The same batch on `device`."""
        return replace(
            self,
            input_ids=self.input_ids.to(device),
            attention_mask=self.attention_mask.to(device),
            position_ids=self.position_ids.to(device),
            targets=None if self.targets is None else self.targets.to(device),
            weights=None if self.weights is None else self.weights.to(device),
        )


class LeftPaddingCollator:
    """Pads sequences on the left to the longest of them and marks the answer tokens."""

    def __init__(self, pad_token_id: int) -> None:
        """Take the id padding is filled with; the attention mask hides it."""
        self._pad_token_id = pad_token_id

    def collate(
        self,
        sequences: Sequence[Sequence[int]],
        answer_lengths: Sequence[int] | None = None,
        weights: Sequence[float] | None = None,
    ) -> GuardBatch:
        """Stack `sequences`; with `answer_lengths` the last tokens of each are its target.

        Raises:
            InvalidBatchError: There are no sequences, or an answer is longer than its sequence
                or empty, or the lengths or weights are not one per sequence.
        """
        if not sequences:
            message = "cannot collate an empty batch"
            raise InvalidBatchError(message)
        width = max(len(ids) for ids in sequences)
        input_ids = torch.full((len(sequences), width), self._pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros(len(sequences), width, dtype=torch.long)
        for row, ids in enumerate(sequences):
            input_ids[row, width - len(ids) :] = torch.tensor(ids, dtype=torch.long)
            attention_mask[row, width - len(ids) :] = 1
        position_ids = (attention_mask.cumsum(dim=1) - 1).clamp(min=0)
        targets = self._targets(sequences, answer_lengths)
        if weights is not None and len(weights) != len(sequences):
            message = f"{len(weights)} weights for {len(sequences)} sequences"
            raise InvalidBatchError(message)
        return GuardBatch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            targets=targets,
            weights=None if weights is None else torch.tensor(weights, dtype=torch.float32),
        )

    @staticmethod
    def _targets(
        sequences: Sequence[Sequence[int]], answer_lengths: Sequence[int] | None
    ) -> Tensor | None:
        if answer_lengths is None:
            return None
        if len(answer_lengths) != len(sequences) or min(answer_lengths) < 1:
            message = "every sequence needs an answer of at least one token"
            raise InvalidBatchError(message)
        if any(length > len(ids) for length, ids in zip(answer_lengths, sequences, strict=True)):
            message = "an answer is longer than its sequence"
            raise InvalidBatchError(message)
        longest = max(answer_lengths)
        targets = torch.full((len(sequences), longest), IGNORE_INDEX, dtype=torch.long)
        for row, (ids, length) in enumerate(zip(sequences, answer_lengths, strict=True)):
            targets[row, longest - length :] = torch.tensor(ids[len(ids) - length :])
        return targets


def batchable(sequences: Sequence[Sequence[int]]) -> list[EncodedMessage]:
    """The sequences as one-item messages, so `LengthGroupedBatcher` can group them by length.

    The messages are built without validation, because copying every id into a validated tuple
    would double the memory of the whole fold's tokens for nothing.
    """
    return [EncodedMessage.model_construct(item_ids=(tuple(ids),)) for ids in sequences]
