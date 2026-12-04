"""The labelled pair rows joined to their sampling design, message text and channel."""

from typing import Any

import polars as pl

from banhammer.core.constants import Language, Verdict
from banhammer.models import ExampleRole, MessageText
from banhammer.training_data.constants import (
    CHANNELS_NAME,
    MESSAGES_NAME,
    SAMPLING_NAME,
    Column,
    LabelOrigin,
)
from banhammer.training_data.errors import TrainingDataBuildError
from banhammer.training_data.example_factory import ExampleDraft


class PoolRows:
    """Attaches what the pairs table lacks and turns each row into a training draft.

    That is the stratum and inclusion probability of the pair, and the text and the channel of
    its message. Each side table must have one row for every pair or message the rows name, and
    no more than one, or the build stops with a count: a missing text or a missing weight is
    never guessed.
    """

    def __init__(
        self, sampling: pl.DataFrame, messages: pl.DataFrame, channels: pl.DataFrame
    ) -> None:
        """Take the sampling design (by pair), the message texts and the message channels."""
        self._sampling = sampling.select(
            Column.PAIR_ID, Column.SOURCE, Column.INCLUSION_PROBABILITY
        )
        self._messages = messages.select(Column.MESSAGE_ID, Column.TEXT)
        self._channels = channels.select(Column.MESSAGE_ID, Column.CHANNEL_ID)

    def drafts(self, rows: pl.DataFrame) -> list[ExampleDraft]:
        """The training drafts of `rows`, one per row and in its order.

        `rows` has the columns of the pairs table and `verdict`, `severity`, `rule_ids` and
        `label_origin` of the resolved labels.

        Raises:
            TrainingDataBuildError: A row has no entry in a side table, or a side table has two
                for one key. The message names the table and counts the rows.
        """
        joined = self._join(rows, SAMPLING_NAME, self._sampling, Column.PAIR_ID, Column.SOURCE)
        joined = self._join(joined, MESSAGES_NAME, self._messages, Column.MESSAGE_ID, Column.TEXT)
        joined = self._join(
            joined, CHANNELS_NAME, self._channels, Column.MESSAGE_ID, Column.CHANNEL_ID
        )
        return [self._draft(row) for row in joined.iter_rows(named=True)]

    @staticmethod
    def _draft(row: dict[str, Any]) -> ExampleDraft:
        return ExampleDraft(
            pair_id=row[Column.PAIR_ID],
            ruleset_id=row[Column.RULESET_ID],
            language=Language(row[Column.LANGUAGE]),
            fold=row[Column.FOLD],
            role=ExampleRole(row[Column.ROLE]),
            ruleset_heldout=row[Column.RULESET_HELDOUT],
            message=MessageText(text=row[Column.TEXT], parent=row[Column.PARENT_TEXT]),
            channel_id=row[Column.CHANNEL_ID],
            verdict=Verdict(row[Column.VERDICT]),
            severity=row[Column.SEVERITY],
            rule_ids=tuple(row[Column.RULE_IDS]),
            inclusion_probability=row[Column.INCLUSION_PROBABILITY],
            source=row[Column.SOURCE],
            label_origin=LabelOrigin(row[Column.LABEL_ORIGIN]),
        )

    @staticmethod
    def _join(
        rows: pl.DataFrame, name: str, table: pl.DataFrame, key: str, filled: str
    ) -> pl.DataFrame:
        joined = rows.join(table, on=key, how="left", maintain_order="left")
        if joined.height != rows.height:
            message = f"the {name} hold a key more than once: {joined.height - rows.height} extra"
            raise TrainingDataBuildError(message)
        missing = joined[filled].null_count()
        if missing:
            message = f"{missing} pair row(s) have no entry in the {name}"
            raise TrainingDataBuildError(message)
        return joined
