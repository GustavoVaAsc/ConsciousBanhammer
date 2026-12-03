"""The two strata of the bootstrap: ordinary pairs by ruleset, contrast pairs by channel."""

import numpy as np

from banhammer.evaluation.cluster_layout import ClusterLayout
from banhammer.evaluation.evaluation_data import EvaluationData
from banhammer.evaluation.metrics import IntArray


class StratifiedDraw:
    """Draws a resample of a set of pairs from two independent strata.

    Ordinary pairs are resampled by ruleset, then by channel within each drawn ruleset (when
    `channel_level` is set), then by pair within each drawn channel. A contrast pair is one
    message under two rulesets (proposal 4.5), so it has no single ruleset: the complete contrast
    pairs are their own stratum, resampled by the channel of their message and then by contrast
    pair, and never split. Each stratum keeps its own size, and a stratum with no pairs is skipped.

    The nesting of channels in rulesets is approximate: a channel that has pairs under several
    rulesets counts as one cluster in each, so a draw does not tie its copies together.
    """

    def __init__(self, data: EvaluationData, *, channel_level: bool) -> None:
        """Index the strata of `data`, where `data` already holds only complete contrast pairs."""
        member = data.inputs.contrast_member
        ordinary_levels = [data.ruleset_codes, data.channel_codes][: 2 if channel_level else 1]
        self._strata: list[tuple[IntArray, ClusterLayout]] = []
        for rows, levels in (
            (np.flatnonzero(~member), ordinary_levels),
            (np.flatnonzero(member), [data.channel_codes]),
        ):
            if rows.size:
                layout = ClusterLayout([level[rows] for level in levels], data.unit_codes[rows])
                self._strata.append((rows, layout))

    def draw(self, rng: np.random.Generator) -> IntArray:
        """The indices of the pairs of one resample, ordinary pairs first."""
        return np.concatenate([rows[layout.draw(rng)] for rows, layout in self._strata])
