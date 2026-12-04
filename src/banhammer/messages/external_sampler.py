"""The draw of the messages of one external set: a simple random sample in each group (D44)."""

import numpy as np
import polars as pl

from banhammer.messages.constants import ExternalField, MiningColumn
from banhammer.messages.external_settings import ExternalDrawSettings

TOXIC = "_toxic"


class ExternalSampler:
    """Draws a quota of the label-toxic rows and a quota of the others, of each source group.

    The groups are the human-written and the AI-generated rows, each split by the label into
    toxic (at `toxic_from` or more) and other, a missing label counting as other. Within a group
    the draw is simple random without replacement, so each row has the probability
    `drawn / group size` of being drawn, recorded as `draw_probability`; a quota that covers its
    group takes it whole, with probability 1.
    """

    def __init__(self, rng: np.random.Generator) -> None:
        """Draw with `rng`, a stream of the seeder."""
        self._rng = rng

    def draw(self, table: pl.DataFrame, settings: ExternalDrawSettings) -> pl.DataFrame:
        """The drawn rows of `table`, with `draw_probability`, ordered by group and source key.

        `table` has the fields of `ExternalField`.
        """
        toxic = pl.col(ExternalField.LABEL) >= settings.toxic_from
        ordered = table.with_columns(toxic.fill_null(value=False).alias(TOXIC)).sort(
            ExternalField.AI_GENERATED, TOXIC, ExternalField.SOURCE_KEY
        )
        groups = ordered.partition_by(ExternalField.AI_GENERATED, TOXIC, maintain_order=True)
        drawn = [self._draw_group(group, settings) for group in groups]
        return (
            pl.concat(drawn)
            if drawn
            else ordered.head(0).with_columns(pl.lit(0.0).alias(MiningColumn.DRAW_PROBABILITY))
        )

    def _draw_group(self, group: pl.DataFrame, settings: ExternalDrawSettings) -> pl.DataFrame:
        quota = settings.toxic_quota if group[TOXIC][0] else settings.other_quota
        size = min(quota, group.height)
        chosen = np.sort(self._rng.choice(group.height, size=size, replace=False))
        return group[chosen].with_columns(
            pl.lit(size / group.height).alias(MiningColumn.DRAW_PROBABILITY)
        )
