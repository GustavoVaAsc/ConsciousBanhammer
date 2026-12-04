"""The command flags of the enriched pool: the frozen flags, the mined flags and the exempt rest.

Mined messages pass the command filter (D39) in a stage of their own, because the frozen filter
ran on the frozen pool only; external messages skip it (D44): they are labelled comments, not bot
invocations. The invariants hold the enriched pool to the same rule as the frozen one, every
message flagged and no flag for an absent message, so the exempt ones are counted as judged and
never excluded.
"""

import polars as pl

from banhammer.messages import EnrichmentSource
from banhammer.pairing.constants import Column
from banhammer.pairing.exclusions import MessageExclusions

FILTERED_SOURCES = (EnrichmentSource.RANDOM.value, EnrichmentSource.MINED.value)


class EnrichmentExclusions:
    """Joins the flags of the two filtered strata into those of the enriched pool."""

    def __init__(self, frozen: MessageExclusions, mined: MessageExclusions) -> None:
        """Join the flags of the frozen pool and of the mined messages."""
        self._frozen = frozen
        self._mined = mined

    def for_pool(self, message_sources: pl.DataFrame) -> MessageExclusions:
        """The exclusions of the messages in `message_sources`, the strata of the enriched pool.

        Flags of messages that are not in the pool (mined messages the language filter dropped)
        are left out. A message of a filtered stratum without a flag stays unjudged, so the
        coverage check names it.
        """
        pool = frozenset(message_sources[Column.MESSAGE_ID])
        exempt = frozenset(
            message_sources.filter(~pl.col(Column.SOURCE).is_in(FILTERED_SOURCES))[
                Column.MESSAGE_ID
            ]
        )
        judged = self._frozen.judged_ids | self._mined.judged_ids | exempt
        excluded = self._frozen.excluded_ids | self._mined.excluded_ids
        return MessageExclusions(judged_ids=judged & pool, excluded_ids=excluded & pool)
