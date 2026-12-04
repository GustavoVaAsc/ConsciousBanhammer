"""The seeded draw of the owner's dev set: half uniform, half from the pairs with a hit."""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

import polars as pl

from banhammer.labeling.constants import (
    DEV_ORDER_SALT,
    DEV_RANK_SALT,
    HIT_RULES_COLUMN,
    PAIR_ID_COLUMN,
    VERDICT_COLUMN,
)
from banhammer.labeling.dev_records import DevReport, DevSource, DevStratum


@dataclass(frozen=True)
class DevDraw:
    """The pairs of the dev draw in the order they are shown, where each came from, the report."""

    pair_ids: list[str]
    sources: dict[str, DevSource]
    report: DevReport


class DevSampler:
    """Draws the owner's dev set from the pairs Stage 1 answered, and never changes it once drawn.

    `size // 2` pairs are drawn uniformly from all the answered pairs, and the rest from the
    pairs with at least one hit that the uniform draw did not take, so no pair is drawn twice.
    A pair is ranked by a hash of the seed and its id, so the draw depends on the seed and the
    pool, not on row order, and a pair that ranks low in a pool ranks low in a larger one.

    The owner labels the items of a draw, so a draw is frozen: the pairs of an earlier draw are
    kept, with the half each came from, and only the shortfall is drawn, from the pairs that are
    not in it. A pool that grew, a hit set that changed after a new threshold or a new run, or a
    larger `size` never replaces a pair the owner has seen. Pairs that fall short of a half are
    reported. New pairs are shown after the kept ones, in an order that does not give their half
    away. It works on the labels of a partial run: only the answered pairs it holds are in the
    pool.
    """

    def __init__(self, size: int, seed: int) -> None:
        """Take the number of pairs to draw and the seed of the ranking."""
        self._size = size
        self._seed = seed

    def draw(self, labels: pl.DataFrame, frozen: Sequence[DevStratum] = ()) -> DevDraw:
        """Draw from `labels` (`pair_id`, `verdict`, `hit_rules`), keeping the `frozen` pairs.

        A pair with a null verdict was not answered by Stage 1 and is never newly drawn.
        """
        answered = labels.select(PAIR_ID_COLUMN, VERDICT_COLUMN, HIT_RULES_COLUMN).filter(
            pl.col(VERDICT_COLUMN).is_not_null()
        )
        kept = {stratum.pair_id: stratum.source for stratum in frozen}
        free = answered.filter(~pl.col(PAIR_ID_COLUMN).is_in(list(kept)))
        uniform_want = self._size // 2
        hit_want = self._size - uniform_want
        kept_uniform = sum(source is DevSource.UNIFORM for source in kept.values())
        kept_hit = len(kept) - kept_uniform
        uniform_ids = self._top(free[PAIR_ID_COLUMN].to_list(), uniform_want - kept_uniform)
        with_hit = answered.filter(pl.col(HIT_RULES_COLUMN).list.len() > 0)
        hit_pool = free.filter(
            (pl.col(HIT_RULES_COLUMN).list.len() > 0) & ~pl.col(PAIR_ID_COLUMN).is_in(uniform_ids)
        )
        hit_ids = self._top(hit_pool[PAIR_ID_COLUMN].to_list(), hit_want - kept_hit)
        added = sorted(
            [*uniform_ids, *hit_ids], key=lambda pair_id: self._key(DEV_ORDER_SALT, pair_id)
        )
        sources = (
            kept
            | dict.fromkeys(uniform_ids, DevSource.UNIFORM)
            | dict.fromkeys(hit_ids, DevSource.HIT)
        )
        report = DevReport(
            size=self._size,
            uniform=kept_uniform + len(uniform_ids),
            hit=kept_hit + len(hit_ids),
            hit_short=kept_hit + len(hit_ids) < hit_want,
            kept=len(kept),
            added=len(added),
            labelled_pairs=answered.height,
            pairs_with_hit=with_hit.height,
            unanswered_excluded=labels.height - answered.height,
        )
        return DevDraw([*kept, *added], sources, report)

    def _top(self, pair_ids: list[str], count: int) -> list[str]:
        ranked = sorted(pair_ids, key=lambda pair_id: self._key(DEV_RANK_SALT, pair_id))
        return ranked[: max(count, 0)]

    def _key(self, salt: str, pair_id: str) -> str:
        return hashlib.sha256(f"{salt}|{self._seed}|{pair_id}".encode()).hexdigest()
