"""The hand-check sample of judged candidates."""

import numpy as np
import polars as pl

from banhammer.labeling.constants import (
    IS_BOT_COMMAND_COLUMN,
    IS_CANDIDATE_COLUMN,
    MESSAGE_ID_COLUMN,
    TEXT_COLUMN,
)


class CommandSampler:
    """Draws a seeded sample of candidates, half answered yes and half answered no.

    The sample is what a person checks to learn how far the judge can be trusted, so both
    answers are in it in equal numbers (the extra row of an odd size is a no). A class with too
    few answered candidates is not topped up from the other; a candidate the judge could not
    answer is never sampled. Rows are chosen from the candidates sorted by
    message id, so the draw depends on the seed and the pool, not on row order, and come out
    shuffled so their order does not give the answer away. The text of each message is included,
    so the file is data and never goes into logs.
    """

    def __init__(self, sample_size: int, rng: np.random.Generator) -> None:
        """Take the size and the generator, drawn from a `Seeder` stream."""
        self._sample_size = sample_size
        self._rng = rng

    def draw(self, messages: pl.DataFrame, flags: pl.DataFrame) -> pl.DataFrame:
        """The sample rows: message id, text and the judge's answer.

        `messages` has `message_id` and `text`; `flags` is the classifier's output for them.
        """
        judged = (
            flags.filter(pl.col(IS_CANDIDATE_COLUMN))
            .join(messages.select(MESSAGE_ID_COLUMN, TEXT_COLUMN), on=MESSAGE_ID_COLUMN)
            .select(MESSAGE_ID_COLUMN, TEXT_COLUMN, IS_BOT_COMMAND_COLUMN)
            .drop_nulls(IS_BOT_COMMAND_COLUMN)
            .sort(MESSAGE_ID_COLUMN)
        )
        yes_quota = self._sample_size // 2
        chosen = pl.concat(
            [
                self._take(judged.filter(pl.col(IS_BOT_COMMAND_COLUMN)), yes_quota),
                self._take(
                    judged.filter(~pl.col(IS_BOT_COMMAND_COLUMN)), self._sample_size - yes_quota
                ),
            ]
        )
        return chosen[self._rng.permutation(chosen.height)]

    def _take(self, frame: pl.DataFrame, count: int) -> pl.DataFrame:
        return frame[self._rng.permutation(frame.height)[:count]]
