"""The pairs of the new messages: tested and training-only pairs, and their roles (D44)."""

from dataclasses import dataclass

import polars as pl

from banhammer.core.seeding import Seeder
from banhammer.pairing.constants import (
    ENRICHMENT_STREAM,
    TRAINING_ONLY_STREAM,
    Column,
    LeftOutReason,
)
from banhammer.pairing.fold_roles import ID_COLUMNS, expand_roles, expand_training_only_roles
from banhammer.pairing.pair_sampler import PairSampler, with_pair_ids
from banhammer.pairing.settings import FoldPlan


@dataclass(frozen=True)
class NewPairs:
    """The pairs the new messages draw: `tested` have a fold, `training` are training-only."""

    tested: pl.DataFrame
    training: pl.DataFrame

    def message_ids(self) -> pl.Series:
        """The distinct ids of the messages paired, tested or training-only."""
        return pl.concat(
            [self.tested[Column.MESSAGE_ID], self.training[Column.MESSAGE_ID]]
        ).unique()


class NewPairDrawer:
    """Draws the pairs of the new messages from streams of their own.

    Each ruleset draws, in every fold, the quota of the enriched plan from the new tested messages
    of that fold and of its language, one message for each duplicate group, as the frozen pairs
    were drawn. It then draws `training_only_quota` training-only messages of its language, when
    there are any. The streams are not those of the frozen draw, so no frozen pair can move.
    """

    def __init__(self, plan: FoldPlan, training_only_quota: int, seeder: Seeder) -> None:
        """Draw the quotas of `plan` and `training_only_quota` from streams of `seeder`."""
        self._plan = plan
        self._quota = training_only_quota
        self._seeder = seeder

    def draw(self, rulesets: pl.DataFrame, partitions: pl.DataFrame) -> NewPairs:
        """Pair the new messages of `partitions` with the rulesets, which have a `fold` each.

        Raises:
            QuotaError: A fold has fewer duplicate groups of a ruleset's language than its quota,
                or the training-only messages of a language fewer than the quota.
        """
        sampler = PairSampler(self._plan, self._seeder, ENRICHMENT_STREAM)
        return NewPairs(
            sampler.sample(rulesets, partitions), self._training_pairs(rulesets, partitions)
        )

    def roles(self, drawn: NewPairs, rulesets: pl.DataFrame) -> pl.DataFrame:
        """The rows of every fold of the drawn pairs: tested pairs, then training-only ones."""
        folds = self._plan.outer_folds
        return pl.concat(
            [
                expand_roles(drawn.tested, rulesets, folds),
                expand_training_only_roles(drawn.training, rulesets, folds),
            ]
        )

    def _training_pairs(self, rulesets: pl.DataFrame, partitions: pl.DataFrame) -> pl.DataFrame:
        reason = pl.col(Column.LEFT_OUT_REASON) == LeftOutReason.TRAINING_ONLY.value
        pool = partitions.filter(reason).sort(Column.MESSAGE_ID)
        languages = set(pool[Column.LANGUAGE])
        drawn = [
            self._draw_for(str(ruleset[Column.RULESET_ID]), pool, str(ruleset[Column.LANGUAGE]))
            for ruleset in rulesets.sort(Column.RULESET_ID).iter_rows(named=True)
            if self._quota and ruleset[Column.LANGUAGE] in languages
        ]
        if not drawn:
            return pl.DataFrame(schema=dict.fromkeys(ID_COLUMNS, pl.String))
        return pl.concat(drawn).select(*ID_COLUMNS)

    def _draw_for(self, ruleset_id: str, pool: pl.DataFrame, language: str) -> pl.DataFrame:
        chosen = PairSampler.draw_groups(
            pool.filter(pl.col(Column.LANGUAGE) == language),
            self._quota,
            self._seeder.numpy_generator(f"{TRAINING_ONLY_STREAM}.{ruleset_id}"),
            f"{ruleset_id} among the training-only messages",
        )
        return with_pair_ids(chosen, ruleset_id)
