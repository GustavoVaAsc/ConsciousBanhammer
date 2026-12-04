"""Sampling of the messages each ruleset is paired with (D11 step 5, D42; proposal 4.5, 4.6)."""

import numpy as np
import polars as pl

from banhammer.core.constants import PAIR_ID_SEPARATOR
from banhammer.core.seeding import Seeder
from banhammer.pairing.constants import SAMPLING_STREAM, Column
from banhammer.pairing.errors import QuotaError
from banhammer.pairing.settings import FoldPlan

PAIR_COLUMNS = (
    Column.PAIR_ID,
    Column.RULESET_ID,
    Column.MESSAGE_ID,
    Column.LANGUAGE,
    Column.FOLD,
)


class PairSampler:
    """Draws, for each ruleset, messages of its own language from the channels of every fold."""

    def __init__(self, plan: FoldPlan, seeder: Seeder, stream: str = SAMPLING_STREAM) -> None:
        """Draw the quotas of `plan` from the streams `stream.<ruleset id>` of `seeder`."""
        self._plan = plan
        self._seeder = seeder
        self._stream = stream

    def sample(self, rulesets: pl.DataFrame, messages: pl.DataFrame) -> pl.DataFrame:
        """Return the pairs: one row per sampled (ruleset, message), ordered by ruleset id.

        `rulesets` has the fold that holds each out, and `fold` of the pairs is the fold of the
        message's channel. A ruleset draws, in each fold, at most one message of each duplicate
        group, uniformly: `heldout_messages_per_ruleset` in the fold that holds it out and
        `messages_per_other_fold` in each other fold. Each ruleset has a stream of its own, so
        adding a ruleset leaves the draws of the others unchanged.

        Raises:
            QuotaError: A fold has fewer duplicate groups of a ruleset's language than its quota.
        """
        ordered = rulesets.sort(Column.RULESET_ID)
        pools = messages.filter(pl.col(Column.FOLD).is_not_null()).sort(Column.MESSAGE_ID)
        drawn = [self._draw(ruleset, pools) for ruleset in ordered.iter_rows(named=True)]
        return pl.concat(drawn).select(*PAIR_COLUMNS)

    def _draw(self, ruleset: dict[str, object], pools: pl.DataFrame) -> pl.DataFrame:
        pool = pools.filter(pl.col(Column.LANGUAGE) == ruleset[Column.LANGUAGE])
        ruleset_id = str(ruleset[Column.RULESET_ID])
        ruleset_fold = int(str(ruleset[Column.FOLD]))
        rng = self._seeder.numpy_generator(f"{self._stream}.{ruleset_id}")
        chosen = pl.concat(
            [
                self.draw_groups(
                    pool.filter(pl.col(Column.FOLD) == fold),
                    self._plan.quota(ruleset_fold, fold),
                    rng,
                    f"{ruleset_id} in fold {fold}",
                )
                for fold in range(1, self._plan.outer_folds + 1)
            ]
        )
        return with_pair_ids(chosen, ruleset_id)

    @staticmethod
    def draw_groups(
        pool: pl.DataFrame, quota: int, rng: np.random.Generator, where: str
    ) -> pl.DataFrame:
        """Draw `quota` messages of `pool`, uniformly, at most one of each duplicate group.

        Raises:
            QuotaError: `pool` has fewer duplicate groups than `quota`; `where` names the draw.
        """
        groups = pool[rng.permutation(pool.height)].unique(
            subset=Column.DUP_GROUP_ID, keep="first", maintain_order=True
        )
        if groups.height < quota:
            message = f"{where}: {groups.height} duplicate groups of its language, quota {quota}"
            raise QuotaError(message)
        return groups.head(quota)


def with_pair_ids(chosen: pl.DataFrame, ruleset_id: str) -> pl.DataFrame:
    """Pair the messages of `chosen` with `ruleset_id`, adding `ruleset_id` and `pair_id`."""
    return chosen.with_columns(
        pl.lit(ruleset_id).alias(Column.RULESET_ID),
        (pl.lit(ruleset_id + PAIR_ID_SEPARATOR) + pl.col(Column.MESSAGE_ID)).alias(Column.PAIR_ID),
    )
