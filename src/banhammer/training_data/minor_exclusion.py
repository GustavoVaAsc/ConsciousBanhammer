"""The pairs the minors guard flags, left out of the training data (D44)."""

from collections.abc import Sequence

import polars as pl

from banhammer.labeling import MinorPairScreen
from banhammer.training_data.constants import MESSAGES_NAME, Column, LeftOutReason
from banhammer.training_data.errors import TrainingDataBuildError
from banhammer.training_data.records import ExtraExample


class MinorExclusion:
    """Takes every row of a pair out of the pairs when the guard flags its message or parent.

    The guard is the one the pilot and dev exports use (`MinorPairScreen`), and it reads the text
    as the annotator would: the cut-off bot invocation, then the text. A flagged pair is left out
    of every fold, as a training row and as a test row, and only its id and the count of its rows
    are kept. The extra examples (synthetic, from outside the pool) go through the same guard.
    """

    def __init__(self, screen: MinorPairScreen) -> None:
        """Screen with `screen`."""
        self._screen = screen

    def split(
        self, pairs: pl.DataFrame, messages: pl.DataFrame
    ) -> tuple[pl.DataFrame, pl.DataFrame]:
        """The pairs that stay, and the rows left out with their `pair_id` and `reason`.

        `messages` has `message_id` and `text`, and may have `invocation`.

        Raises:
            TrainingDataBuildError: A pair names a message that `messages` does not hold.
        """
        flagged = self._screen.flagged(self._items(pairs, messages))
        is_flagged = pl.col(Column.PAIR_ID).is_in(flagged)
        excluded = pairs.filter(is_flagged).select(
            Column.PAIR_ID, pl.lit(LeftOutReason.MINOR_EXCLUDED.value).alias(Column.REASON)
        )
        return pairs.filter(~is_flagged), excluded

    def split_extras(self, extras: Sequence[ExtraExample]) -> tuple[tuple[ExtraExample, ...], int]:
        """The extra examples the guard does not flag, and how many it flags.

        The guard reads the message and the parent of each, as it does for a pair.
        """
        if not extras:
            return (), 0
        items = pl.DataFrame(
            {
                Column.PAIR_ID: [extra.example_id for extra in extras],
                Column.TEXT: [extra.message.text for extra in extras],
                Column.PARENT_TEXT: [extra.message.parent for extra in extras],
            },
            schema_overrides={Column.PARENT_TEXT: pl.String},
        )
        flagged = set(self._screen.flagged(items))
        kept = tuple(extra for extra in extras if extra.example_id not in flagged)
        return kept, len(extras) - len(kept)

    @staticmethod
    def _items(pairs: pl.DataFrame, messages: pl.DataFrame) -> pl.DataFrame:
        carried = [Column.INVOCATION] if Column.INVOCATION in messages.columns else []
        items = (
            pairs.select(Column.PAIR_ID, Column.MESSAGE_ID, Column.PARENT_TEXT)
            .unique(subset=Column.PAIR_ID, keep="first", maintain_order=True)
            .join(
                messages.select(Column.MESSAGE_ID, Column.TEXT, *carried).unique(
                    subset=Column.MESSAGE_ID, keep="first"
                ),
                on=Column.MESSAGE_ID,
                how="left",
                maintain_order="left",
            )
        )
        missing = items[Column.TEXT].null_count()
        if missing:
            message = f"{missing} pair(s) have no entry in the {MESSAGES_NAME}"
            raise TrainingDataBuildError(message)
        return items
