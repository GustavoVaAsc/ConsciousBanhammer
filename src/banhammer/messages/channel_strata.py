"""The stratum of a channel: its rank by number of candidate messages, cut into equal groups.

Functional module: one stateless expression shared by the sampler of the pool and by the mining
design, which must give a mined message the stratum the sampler would have given it.
"""

import polars as pl

from banhammer.messages.constants import Column

CHANNEL_SIZE = "_channel_size"


def channel_strata(sizes: pl.DataFrame, strata: int) -> pl.DataFrame:
    """The `stratum` of every channel of `sizes`, which has `channel_id` and a size column.

    Channels are ranked by their size, then by channel id, and cut into `strata` groups of
    (nearly) equal channel count: the deciles of channel size when `strata` is 10.
    """
    return sizes.sort(CHANNEL_SIZE, Column.CHANNEL_ID).select(
        Column.CHANNEL_ID,
        (pl.int_range(pl.len()) * strata // pl.len()).alias(Column.STRATUM),
    )
