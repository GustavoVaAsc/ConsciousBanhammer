"""The screen that keeps pairs with sexual content involving minors out of the exports (D44)."""

import polars as pl

from banhammer.labeling.constants import (
    INVOCATION_COLUMN,
    PAIR_ID_COLUMN,
    PARENT_TEXT_COLUMN,
    TEXT_COLUMN,
)
from banhammer.messages import TextScreen


class MinorPairScreen:
    """Finds the pairs whose target message or parent the minors guard flags.

    The frozen pool was built before the guard existed, so a pair that holds such content may be
    in it. The exports an annotator or the owner reads are screened with the same guard the
    mining uses. The screen reads the text as shown and returns pair ids and nothing else, so a
    flagged text never reaches a log or a report.
    """

    def __init__(self, screen: TextScreen) -> None:
        """Screen with the minors guard of `screen`."""
        self._screen = screen

    def flagged(self, items: pl.DataFrame) -> list[str]:
        """The `pair_id` of each row of `items` whose `text` or `parent_text` the guard flags."""
        targets = self._screen.flags(self._shown_text(items))
        parents = self._screen.flags(items[PARENT_TEXT_COLUMN].fill_null("").to_list())
        return items.filter(pl.Series(targets | parents))[PAIR_ID_COLUMN].to_list()

    @staticmethod
    def _shown_text(items: pl.DataFrame) -> list[str]:
        """The target as the annotator reads it: the cut-off invocation, then the text.

        The parent needs no such step: it comes from `pairs.parquet` as the pool wrote it, with
        its invocation still in it, and is exported as it is.
        """
        columns = (
            [INVOCATION_COLUMN, TEXT_COLUMN]
            if INVOCATION_COLUMN in items.columns
            else [TEXT_COLUMN]
        )
        joined = pl.concat_str(columns, separator=" ", ignore_nulls=True).alias(TEXT_COLUMN)
        return items.select(joined)[TEXT_COLUMN].to_list()
