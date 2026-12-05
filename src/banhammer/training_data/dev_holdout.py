"""The owner's dev draw, held out of training."""

import polars as pl

from banhammer.models import ExampleRole
from banhammer.training_data.constants import Column, LeftOutReason
from banhammer.training_data.errors import TrainingDataBuildError


class DevHoldOut:
    """Takes the training rows that carry a dev message, or reply to one, out of the rows.

    The dev pairs are the one set of pairs the owner labelled by hand before any model was
    trained, so they stay a gold set the model is checked against: no training row may carry the
    message of a dev pair, whatever its ruleset (the pilot export leaves the same messages out,
    D43), and none may carry it as its parent, because the parent is shown to the model next to
    the message it replies to. Their test rows, and the test rows that reply to them, stay.
    """

    def __init__(self, pairs: pl.DataFrame, dev_pair_ids: frozenset[str]) -> None:
        """Find the messages of the dev pairs in the pairs table.

        Raises:
            TrainingDataBuildError: A dev pair is not a pair of the table. The message gives a
                count, never an id.
        """
        dev_rows = pairs.filter(pl.col(Column.PAIR_ID).is_in(sorted(dev_pair_ids)))
        absent = len(dev_pair_ids) - dev_rows[Column.PAIR_ID].n_unique()
        if absent:
            message = f"{absent} pair(s) of the dev draw are not pairs of the pool"
            raise TrainingDataBuildError(message)
        self._messages = sorted(dev_rows[Column.MESSAGE_ID].unique())

    def split(self, rows: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
        """The rows to train on, and the rows held out with their `pair_id` and `reason`.

        Both keep the order of `rows`. A training row of a dev message is held out as
        `dev_message`, and one whose parent is a dev message as `dev_parent`.
        """
        is_train = pl.col(Column.ROLE) == ExampleRole.TRAIN.value
        own = is_train & pl.col(Column.MESSAGE_ID).is_in(self._messages)
        parent = is_train & pl.col(Column.PARENT_MESSAGE_ID).is_in(self._messages)
        reason = (
            pl.when(own)
            .then(pl.lit(LeftOutReason.DEV_MESSAGE.value))
            .when(parent)
            .then(pl.lit(LeftOutReason.DEV_PARENT.value))
        )
        marked = rows.with_columns(reason.alias(Column.REASON))
        held_back = marked.filter(pl.col(Column.REASON).is_not_null())
        trainable = marked.filter(pl.col(Column.REASON).is_null()).drop(Column.REASON)
        return trainable, held_back.select(Column.PAIR_ID, Column.REASON)
