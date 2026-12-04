"""The inclusion probability of every pair of the enriched pool under its sampling design (D44).

A pair of ruleset `r` and message `m` is in the final sample through one of two draws, and the
probability that it is in it is the sum over the two, which are disjoint events:

    pi(r, m) = pi_R(m) * q_R(r, m) + (1 - pi_R(m)) * p(m) * q_E(r, m)

`pi_R(m)` is the probability that `m` enters the frozen random pool: the fraction of the
eligible messages of its stratum and language that the pool sampler kept, 0 for a message that
cannot be in it (null-safe). `q_R(r, m)` is the probability that `r` then draws it. `p(m)` is the
probability that `m` is mined, or drawn from its external set, when it is not in the frozen pool,
and `q_E(r, m)` the probability that `r` then draws it from the enriched pool. Each `q` is that of
the pair sampler: `r` draws `quota` messages of one fold and language uniformly, one for each
duplicate group, so a message of a group of `s` members of `G` groups is drawn with probability
`quota / (s * G)`. A message not in a pool is taken as the only member of its group there, which
is what it would be.

A training-only message is never in the frozen pool and is drawn by every ruleset of its language
from the training-only messages of that language: `pi(r, m) = p(m) * quota / (s * G)`.

Two approximations remain, and both are documented in `docs/enrichment.md`. The formula treats
the duplicate groups as exchangeable: it is exact when every group has one member, and groups of
several members are drawn a little more often than `quota / G` says. And `pi_R(m)` is the
fraction of the eligible messages of the stratum and language of `m` that the pool sampler kept,
not the probability of its window: the sampler draws windows of consecutive messages, so the
fraction is the stratum's expected share, which is exact only when the sampler draws messages one
by one.

A probability above 1 is never clipped away: it is counted, logged and raised
(`InclusionProbabilityError`), because it means the design counts are wrong. Only float noise
above 1 is clipped.
"""

import logging
from dataclasses import dataclass

import polars as pl

from banhammer.pairing.constants import Column
from banhammer.pairing.errors import InclusionProbabilityError
from banhammer.pairing.settings import FoldPlan

logger = logging.getLogger(__name__)

FLOAT_NOISE = 1e-9
RAW_PROBABILITY = "_raw_probability"
GROUPS = "_groups"
SIZE_IN_POOL = "_size"
RULESET_FOLD = "_ruleset_fold"
FROZEN = "frozen"
ENRICHED = "enriched"
TRAINING = "training"


@dataclass(frozen=True)
class DrawPlans:
    """The three draws behind the pairs: the frozen plan, the enriched plan and the training quota.

    `training_only_quota` is the number of training-only pairs each ruleset draws.
    """

    frozen: FoldPlan
    enriched: FoldPlan
    training_only_quota: int


class PairInclusion:
    """Computes the inclusion probability of the pairs from the draws that made them."""

    def __init__(self, plans: DrawPlans) -> None:
        """Compute under `plans`, the plans the pairs were drawn with."""
        self._plans = plans

    def compute(
        self, pairs: pl.DataFrame, messages: pl.DataFrame, rulesets: pl.DataFrame
    ) -> pl.DataFrame:
        """`pair_id`, `source` and `inclusion_probability` of each pair of `pairs`, in its order.

        `pairs` has `pair_id`, `ruleset_id` and `message_id`, one row for each pair. `messages`
        has, for every message of the enriched pool, `message_id`, `language`, `dup_group_id`,
        `fold` (null for a training-only message), `source`, `training_only`, `is_new` (true for
        the messages the enrichment added), `pool_probability` and `draw_probability`;
        `rulesets` has `ruleset_id` and the `fold` that holds it out.
        """
        tested = pl.col(Column.FOLD).is_not_null()
        in_frozen = ~pl.col(Column.IS_NEW) & tested
        in_enriched = pl.col(Column.IS_NEW) & tested & ~pl.col(Column.TRAINING_ONLY)
        table = (
            self._with_pool(messages, FROZEN, in_frozen, [Column.FOLD, Column.LANGUAGE])
            .pipe(self._with_pool, ENRICHED, in_enriched, [Column.FOLD, Column.LANGUAGE])
            .pipe(self._with_pool, TRAINING, pl.col(Column.TRAINING_ONLY), [Column.LANGUAGE])
        )
        joined = pairs.select(Column.PAIR_ID, Column.RULESET_ID, Column.MESSAGE_ID).join(
            table, on=Column.MESSAGE_ID, how="left", maintain_order="left"
        )
        joined = joined.join(
            rulesets.select(Column.RULESET_ID, pl.col(Column.FOLD).alias(RULESET_FOLD)),
            on=Column.RULESET_ID,
            how="left",
            maintain_order="left",
        )
        raw = joined.select(
            Column.PAIR_ID, Column.SOURCE, self._probability().alias(RAW_PROBABILITY)
        )
        over = raw.filter(pl.col(RAW_PROBABILITY) > 1.0 + FLOAT_NOISE)
        if over.height:
            largest = over.select(pl.col(RAW_PROBABILITY).max()).item()
            logger.error("%d pair(s) have an inclusion probability above 1", over.height)
            message = (
                f"{over.height} pair(s) have an inclusion probability above 1 "
                f"(largest {largest:.6f}): the sampling design is inconsistent"
            )
            raise InclusionProbabilityError(message)
        return raw.select(
            Column.PAIR_ID,
            Column.SOURCE,
            pl.col(RAW_PROBABILITY).clip(upper_bound=1.0).alias(Column.INCLUSION_PROBABILITY),
        )

    def _probability(self) -> pl.Expr:
        plans = self._plans
        pool = pl.col(Column.POOL_PROBABILITY).fill_null(0.0)
        draw = pl.col(Column.DRAW_PROBABILITY).fill_null(0.0)
        frozen = _share(_quota(plans.frozen), FROZEN)
        enriched = _share(_quota(plans.enriched), ENRICHED)
        training = _share(pl.lit(plans.training_only_quota), TRAINING)
        return (
            pl.when(pl.col(Column.TRAINING_ONLY))
            .then(draw * training)
            .otherwise(pool * frozen + (1 - pool) * draw * enriched)
        )

    @staticmethod
    def _with_pool(
        messages: pl.DataFrame, name: str, member: pl.Expr, keys: list[Column]
    ) -> pl.DataFrame:
        """Add the group count of each message's cell and its group's size in the pool `name`."""
        pool = messages.filter(member)
        cells = pool.group_by(keys).agg(pl.col(Column.DUP_GROUP_ID).n_unique().alias(_groups(name)))
        sizes = pool.group_by([*keys, Column.DUP_GROUP_ID]).len().rename({"len": _size(name)})
        return messages.join(cells, on=keys, how="left", maintain_order="left").join(
            sizes, on=[*keys, Column.DUP_GROUP_ID], how="left", maintain_order="left"
        )


def _quota(plan: FoldPlan) -> pl.Expr:
    held_out = pl.col(RULESET_FOLD) == pl.col(Column.FOLD)
    return (
        pl.when(held_out)
        .then(pl.lit(plan.heldout_messages_per_ruleset))
        .otherwise(pl.lit(plan.messages_per_other_fold))
    )


def _share(quota: pl.Expr, name: str) -> pl.Expr:
    """The probability that a ruleset draws a message of the pool `name`, given it is in it."""
    members = pl.col(_size(name)).fill_null(1) * pl.col(_groups(name))
    return (quota / members).fill_null(0.0)


def _groups(name: str) -> str:
    return f"{GROUPS}_{name}"


def _size(name: str) -> str:
    return f"{SIZE_IN_POOL}_{name}"
