"""The seeded draw of the pilot items and of the held-back dev set, stratified by verdict."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import polars as pl

from banhammer.core.constants import Verdict
from banhammer.labeling.constants import PAIR_ID_COLUMN, VERDICT_COLUMN
from banhammer.labeling.pilot_records import PilotClassReport
from banhammer.labeling.settings import PilotSettings


@dataclass(frozen=True)
class PilotDraw:
    """The pilot items and the dev set, as frames of `pair_id` and `verdict`, and the report.

    The pilot frame is in random order, so the order does not give the class away.
    """

    pilot: pl.DataFrame
    dev: pl.DataFrame
    report: tuple[PilotClassReport, ...]


class PilotSampler:
    """Draws the pilot and then the dev set from the pairs by their Stage-1 verdict.

    Each class gets at least `min_per_class` items, or all it has when it has fewer; the rest of
    the size is shared among the classes in proportion to what each has left beyond its
    minimum, by the largest remainder. A class with too few pairs is short and the others fill
    the size, so the size is reached whenever the pool is large enough. The dev set is drawn
    from the pairs the pilot left, so the two never share a pair. Pairs are taken in order of id
    before the seeded draw, so the result depends on the seed and the pool, not on row order.
    """

    def __init__(self, settings: PilotSettings, rng: np.random.Generator) -> None:
        """Take the sizes and a generator drawn from a `Seeder` stream."""
        self._settings = settings
        self._rng = rng

    def draw(self, strata: pl.DataFrame) -> PilotDraw:
        """Draw from `strata`, which has the columns `pair_id` and `verdict`.

        A pair with a null verdict was not answered by Stage 1 and is never drawn.
        """
        pool = strata.select(PAIR_ID_COLUMN, VERDICT_COLUMN).drop_nulls().sort(PAIR_ID_COLUMN)
        pilot = self._take(pool, self._settings.size)
        left = pool.join(pilot.select(PAIR_ID_COLUMN), on=PAIR_ID_COLUMN, how="anti")
        dev = self._take(left, self._settings.dev_size)
        return PilotDraw(pilot, dev, self._report(pool, pilot, dev))

    def _take(self, pool: pl.DataFrame, size: int) -> pl.DataFrame:
        if size == 0:
            return pool.clear()
        quotas = self._quotas(size, self._counts(pool))
        chosen = pl.concat(
            [
                self._pick(pool.filter(pl.col(VERDICT_COLUMN) == verdict.value), quotas[verdict])
                for verdict in Verdict
            ]
        )
        return chosen[self._rng.permutation(chosen.height)]

    def _pick(self, frame: pl.DataFrame, count: int) -> pl.DataFrame:
        return frame[self._rng.permutation(frame.height)[:count]]

    def _quotas(self, size: int, available: Mapping[Verdict, int]) -> dict[Verdict, int]:
        floors = {
            verdict: min(self._settings.min_per_class, count)
            for verdict, count in available.items()
        }
        spare = {verdict: available[verdict] - floors[verdict] for verdict in Verdict}
        total_spare = sum(spare.values())
        extra = max(min(size - sum(floors.values()), total_spare), 0)
        exact = {
            verdict: extra * spare[verdict] / total_spare if total_spare else 0.0
            for verdict in Verdict
        }
        shares = {verdict: int(exact[verdict]) for verdict in Verdict}
        by_remainder = sorted(Verdict, key=lambda v: (shares[v] - exact[v], v.ordinal))
        for verdict in by_remainder[: extra - sum(shares.values())]:
            shares[verdict] += 1
        return {verdict: floors[verdict] + shares[verdict] for verdict in Verdict}

    def _report(
        self, pool: pl.DataFrame, pilot: pl.DataFrame, dev: pl.DataFrame
    ) -> tuple[PilotClassReport, ...]:
        available, drawn, held = self._counts(pool), self._counts(pilot), self._counts(dev)
        minimum = self._settings.min_per_class
        return tuple(
            PilotClassReport(
                verdict=verdict,
                available=available[verdict],
                pilot=drawn[verdict],
                dev=held[verdict],
                pilot_short=drawn[verdict] < minimum,
                dev_short=bool(self._settings.dev_size) and held[verdict] < minimum,
            )
            for verdict in Verdict
        )

    @staticmethod
    def _counts(frame: pl.DataFrame) -> dict[Verdict, int]:
        return {verdict: int((frame[VERDICT_COLUMN] == verdict.value).sum()) for verdict in Verdict}
