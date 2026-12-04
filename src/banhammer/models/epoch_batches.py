"""The batches of one training epoch: shuffled, length-grouped, with context dropout (doc 4.5)."""

from collections.abc import Iterator, Sequence

import numpy as np

from banhammer.models.batching import LengthGroupedBatcher, ModelBatch, PaddingCollator
from banhammer.models.example_encoder import EncodedExample


class EpochBatches:
    """Yields every example of an epoch exactly once, in batches of similar length (D25).

    Before batching, each example with a parent loses it with probability `context_dropout`
    (doc 4.5), drawn afresh every epoch, so the model also learns to judge a message alone. The
    batches are shuffled in chunks and ordered by length within a chunk by `LengthGroupedBatcher`,
    so a seed repeats the epoch and the next epoch, which continues the generator, differs.
    Batches are built on the CPU; the caller moves them to the device.
    """

    def __init__(
        self, batcher: LengthGroupedBatcher, collator: PaddingCollator, context_dropout: float
    ) -> None:
        """Take the batcher, the collator and the probability of dropping a parent."""
        self._batcher = batcher
        self._collator = collator
        self._context_dropout = context_dropout

    def epoch(
        self, examples: Sequence[EncodedExample], rng: np.random.Generator
    ) -> Iterator[ModelBatch]:
        """The labelled batches of one epoch over `examples`."""
        dropped = rng.random(len(examples)) < self._context_dropout
        messages = [
            example.without_context if drop else example.with_context
            for example, drop in zip(examples, dropped, strict=True)
        ]
        for indices in self._batcher.batches(messages, rng):
            yield self._collator.collate([messages[index] for index in indices])
