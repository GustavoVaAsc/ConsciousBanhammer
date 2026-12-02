"""The hand-check sample of judged candidates."""

import numpy as np
import polars as pl

from banhammer.labeling.constants import (
    COMMAND_CLASS_COLUMN,
    IS_CANDIDATE_COLUMN,
    MESSAGE_ID_COLUMN,
    TEXT_COLUMN,
    CommandClass,
)


class CommandSampler:
    """Draws a seeded sample of candidates, stratified over the three classes.

    The sample is what a person checks to learn how far the judge can be trusted, so each class
    is in it in equal numbers; the rows left over when the size is not a multiple of three go to
    the first classes in the order of `CommandClass`. A class with too few answered candidates
    is not topped up from the others; a candidate the judge could not answer is never sampled.
    Rows are chosen from the candidates sorted by message id, so the draw depends on the seed
    and the pool, not on row order, and come out shuffled so their order does not give the
    answer away. The text of each message is included, so the file is data and never goes into
    logs.
    """

    def __init__(self, sample_size: int, rng: np.random.Generator) -> None:
        """Take the size and the generator, drawn from a `Seeder` stream."""
        self._sample_size = sample_size
        self._rng = rng

    def draw(self, messages: pl.DataFrame, flags: pl.DataFrame) -> pl.DataFrame:
        """The sample rows: message id, text and the judge's class.

        `messages` has `message_id` and `text`; `flags` is the classifier's output for them.
        """
        judged = (
            flags.filter(pl.col(IS_CANDIDATE_COLUMN))
            .join(messages.select(MESSAGE_ID_COLUMN, TEXT_COLUMN), on=MESSAGE_ID_COLUMN)
            .select(MESSAGE_ID_COLUMN, TEXT_COLUMN, COMMAND_CLASS_COLUMN)
            .drop_nulls(COMMAND_CLASS_COLUMN)
            .sort(MESSAGE_ID_COLUMN)
        )
        chosen = pl.concat(
            [
                self._take(judged.filter(pl.col(COMMAND_CLASS_COLUMN) == member.value), quota)
                for member, quota in self._quotas().items()
            ]
        )
        return chosen[self._rng.permutation(chosen.height)]

    def _quotas(self) -> dict[CommandClass, int]:
        base, extra = divmod(self._sample_size, len(CommandClass))
        return {member: base + (index < extra) for index, member in enumerate(CommandClass)}

    def _take(self, frame: pl.DataFrame, count: int) -> pl.DataFrame:
        return frame[self._rng.permutation(frame.height)[:count]]
