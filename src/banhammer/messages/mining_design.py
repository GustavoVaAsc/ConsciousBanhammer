"""The sampling design of the mining draw: a simple random sample in each tier (D44).

A message is mined from the raw messages that are not in the frozen pool. In each tier `k`, with
`N_k` such candidates and a quota of `n_k`, `min(n_k, N_k)` of them are drawn uniformly without
replacement, so each has the probability `p_k = min(n_k, N_k) / N_k` of being drawn, known
exactly. That probability, the draw probability, is recorded for every candidate of the tier,
frozen-pool messages included: it is the probability that the message would have been mined had
it not been drawn into the frozen pool, which the inclusion probability of the pairs needs.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl

from banhammer.messages.constants import Column, MiningColumn, Tier
from banhammer.messages.mining_settings import TierSettings

DRAWN_TIERS = (Tier.CRITICAL, Tier.STRONG, Tier.WEAK)


@dataclass(frozen=True)
class DesignedCandidates:
    """The candidates with their draw, and how many each tier held and drew.

    `candidates` has the columns of the miner plus `in_pool`, `draw_probability` and `selected`.
    `population` counts the candidates of each tier outside the frozen pool, the `N_k` of the
    design, and `drawn` how many of them were selected.
    """

    candidates: pl.DataFrame
    population: dict[Tier, int]
    drawn: dict[Tier, int]


class MiningDesign:
    """Draws the mined messages tier by tier and records each tier's draw probability."""

    def __init__(self, settings: TierSettings, rng: np.random.Generator) -> None:
        """Draw the quotas of `settings` with `rng`, a stream of the seeder."""
        self._settings = settings
        self._rng = rng

    def draw(self, candidates: pl.DataFrame, pool_ids: pl.Series) -> DesignedCandidates:
        """Draw each tier from the candidates that are not in `pool_ids`.

        The candidates are ordered by message id before they are drawn, so the draw depends on
        the seed and the candidate set only, not on the order the chunks arrived in.
        """
        flagged = candidates.sort(Column.MESSAGE_ID).with_columns(
            pl.col(Column.MESSAGE_ID).is_in(pool_ids.implode()).alias(MiningColumn.IN_POOL)
        )
        population: dict[Tier, int] = {}
        drawn: dict[Tier, int] = {}
        selected = pl.Series(MiningColumn.SELECTED, [False] * flagged.height, dtype=pl.Boolean)
        probability = pl.Series(MiningColumn.DRAW_PROBABILITY, [0.0] * flagged.height)
        for tier in DRAWN_TIERS:
            in_tier = (flagged[MiningColumn.TIER] == tier.value).to_numpy()
            open_rows = np.flatnonzero(in_tier & ~flagged[MiningColumn.IN_POOL].to_numpy())
            size = min(self._settings.quota(tier), len(open_rows))
            population[tier], drawn[tier] = len(open_rows), size
            if open_rows.size == 0:
                continue
            chosen = self._rng.choice(open_rows, size=size, replace=False)
            selected = selected.scatter(chosen, True)
            probability = probability.scatter(np.flatnonzero(in_tier), size / len(open_rows))
        return DesignedCandidates(flagged.with_columns(probability, selected), population, drawn)
