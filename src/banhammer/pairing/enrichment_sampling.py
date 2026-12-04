"""The message-level design behind `pair_sampling.parquet`: stratum, pool and draw probability.

Every message of the enriched pool gets its `source` (the stratum of the design), the probability
`pool_probability` that it would enter the frozen random pool, and the probability
`draw_probability` that it is mined or drawn from its external set when it is not in that pool.
The first is the fraction of the eligible messages of the message's stratum and language that the
pool sampler kept. `PairInclusion` turns the two probabilities and the pair draws into the
probability of each pair.
"""

import logging

import polars as pl

from banhammer.messages import EnrichmentSource
from banhammer.pairing.constants import Column
from banhammer.pairing.errors import InclusionProbabilityError

logger = logging.getLogger(__name__)

ELIGIBLE = "eligible"
SAMPLED = "_sampled"
POOL_FRACTION = "_pool_fraction"

RANDOM = EnrichmentSource.RANDOM.value
MINED = EnrichmentSource.MINED.value
DISCORD_SOURCES = (RANDOM, MINED)
DESIGN_INPUT = (
    Column.MESSAGE_ID,
    Column.LANGUAGE,
    Column.DUP_GROUP_ID,
    Column.FOLD,
    Column.SOURCE,
    Column.TRAINING_ONLY,
    Column.IS_NEW,
    Column.STRATUM,
    Column.DRAW_PROBABILITY,
)


class SamplingDesign:
    """Builds the table of the design for the messages of the frozen pool and the new ones."""

    def __init__(self, eligible: pl.DataFrame, frozen_draws: pl.DataFrame) -> None:
        """Take the eligible messages per stratum and language, and the frozen draws.

        `eligible` has `stratum`, `language` and `eligible`: the messages the pool sampler could
        have taken, by the channel-size stratum and the language the pool's own identification
        gives them. `frozen_draws` has `message_id` and `draw_probability` for the frozen messages
        that fire a mining signal; the others have no draw.
        """
        self._eligible = eligible.select(Column.STRATUM, Column.LANGUAGE, ELIGIBLE)
        self._draws = frozen_draws.select(Column.MESSAGE_ID, Column.DRAW_PROBABILITY)

    def table(
        self, frozen: pl.DataFrame, new: pl.DataFrame, partitions: pl.DataFrame
    ) -> pl.DataFrame:
        """The design of every message of `frozen` (the messages boundary) and of `new`.

        `new` has the messages boundary columns and `enrichment_source`, `training_only` and
        `draw_probability`; `partitions` the fold of each message of both.

        Raises:
            InclusionProbabilityError: The pool kept more messages in a stratum and language than
                the eligible count of the cell, which the counts of the design cannot explain.
        """
        fractions = self._fractions(frozen)
        folds = partitions.select(Column.MESSAGE_ID, Column.FOLD)
        frozen_rows = (
            frozen.join(self._draws, on=Column.MESSAGE_ID, how="left", maintain_order="left")
            .with_columns(
                pl.lit(RANDOM).alias(Column.SOURCE),
                pl.lit(value=False).alias(Column.TRAINING_ONLY),
                pl.lit(value=False).alias(Column.IS_NEW),
            )
            .join(folds, on=Column.MESSAGE_ID, how="left", maintain_order="left")
        )
        new_rows = (
            new.drop(Column.SOURCE)
            .rename({"enrichment_source": Column.SOURCE})
            .with_columns(pl.lit(value=True).alias(Column.IS_NEW))
            .join(folds, on=Column.MESSAGE_ID, how="left", maintain_order="left")
        )
        both = pl.concat(
            [
                frozen_rows.select(*DESIGN_INPUT),
                new_rows.select(*DESIGN_INPUT),
            ]
        )
        return both.join(
            fractions, on=[Column.STRATUM, Column.LANGUAGE], how="left", maintain_order="left"
        ).select(*self._columns())

    def _fractions(self, frozen: pl.DataFrame) -> pl.DataFrame:
        """The share of each stratum-and-language cell the pool sampler kept."""
        kept = frozen.group_by(Column.STRATUM, Column.LANGUAGE).len(name=SAMPLED)
        cells = kept.join(self._eligible, on=[Column.STRATUM, Column.LANGUAGE], how="full")
        over = cells.filter(pl.col(SAMPLED).fill_null(0) > pl.col(ELIGIBLE).fill_null(0))
        if over.height:
            logger.error("%d stratum-language cell(s) kept more than they hold", over.height)
            message = (
                f"{over.height} stratum-language cell(s) have more pool messages than eligible "
                "ones: the eligible counts do not match the pool"
            )
            raise InclusionProbabilityError(message)
        return self._eligible.join(
            kept, on=[Column.STRATUM, Column.LANGUAGE], how="left", maintain_order="left"
        ).select(
            Column.STRATUM,
            Column.LANGUAGE,
            (pl.col(SAMPLED).fill_null(0) / pl.col(ELIGIBLE)).alias(POOL_FRACTION),
        )

    @staticmethod
    def _columns() -> list[pl.Expr]:
        discord = pl.col(Column.SOURCE).is_in(DISCORD_SOURCES)
        return [
            pl.col(Column.MESSAGE_ID),
            pl.col(Column.LANGUAGE),
            pl.col(Column.DUP_GROUP_ID),
            pl.col(Column.FOLD),
            pl.col(Column.SOURCE),
            pl.col(Column.TRAINING_ONLY),
            pl.col(Column.IS_NEW),
            pl.when(discord)
            .then(pl.col(POOL_FRACTION).fill_null(0.0))
            .otherwise(0.0)
            .alias(Column.POOL_PROBABILITY),
            pl.col(Column.DRAW_PROBABILITY).fill_null(0.0).cast(pl.Float64),
        ]
