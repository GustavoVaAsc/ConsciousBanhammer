"""Sampling of the messages each ruleset is paired with (D11, step 5; proposal 4.5, 4.6)."""

import polars as pl

from banhammer.core.seeding import Seeder
from banhammer.pairing.constants import PAIR_ID_SEPARATOR, SAMPLING_STREAM, Column

PAIR_COLUMNS = (
    Column.PAIR_ID,
    Column.RULESET_ID,
    Column.MESSAGE_ID,
    Column.LANGUAGE,
    Column.PARTITION,
)


class PairSampler:
    """Draws, for each ruleset, messages of its own language from its own partition."""

    def __init__(self, messages_per_ruleset: int, seeder: Seeder) -> None:
        """Draw up to `messages_per_ruleset` messages per ruleset from streams of `seeder`."""
        self._messages_per_ruleset = messages_per_ruleset
        self._seeder = seeder

    def sample(self, rulesets: pl.DataFrame, messages: pl.DataFrame) -> pl.DataFrame:
        """Return the pairs: one row per sampled (ruleset, message), ordered by ruleset id.

        A ruleset draws at most one message of each duplicate group, uniformly, and every message
        of its pool when the pool is smaller than the quota. Each ruleset has a stream of its own,
        so adding a ruleset leaves the draws of the others unchanged.
        """
        ordered = rulesets.sort(Column.RULESET_ID)
        pools = messages.filter(pl.col(Column.PARTITION).is_not_null()).sort(Column.MESSAGE_ID)
        drawn = [self._draw(ruleset, pools) for ruleset in ordered.iter_rows(named=True)]
        return pl.concat(drawn).select(*PAIR_COLUMNS)

    def _draw(self, ruleset: dict[str, object], pools: pl.DataFrame) -> pl.DataFrame:
        pool = pools.filter(
            (pl.col(Column.PARTITION) == ruleset[Column.PARTITION])
            & (pl.col(Column.LANGUAGE) == ruleset[Column.LANGUAGE])
        )
        rng = self._seeder.numpy_generator(f"{SAMPLING_STREAM}.{ruleset[Column.RULESET_ID]}")
        chosen = (
            pool[rng.permutation(pool.height)]
            .unique(subset=Column.DUP_GROUP_ID, keep="first", maintain_order=True)
            .head(self._messages_per_ruleset)
        )
        ruleset_id = str(ruleset[Column.RULESET_ID])
        return chosen.with_columns(
            pl.lit(ruleset_id).alias(Column.RULESET_ID),
            (pl.lit(ruleset_id + PAIR_ID_SEPARATOR) + pl.col(Column.MESSAGE_ID)).alias(
                Column.PAIR_ID
            ),
        )
