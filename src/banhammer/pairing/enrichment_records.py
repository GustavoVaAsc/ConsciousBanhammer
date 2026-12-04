"""The schema of `pair_sampling.parquet` and the manifest of the enrichment build (D44)."""

import pandera.polars as pa
from pydantic import BaseModel, ConfigDict

from banhammer.messages import EnrichmentPoolCounts, EnrichmentSource
from banhammer.pairing.constants import WEIGHTS_APPROXIMATE_NOTE
from banhammer.pairing.enrichment_prefix import FrozenPrefix
from banhammer.pairing.enrichment_settings import EnrichmentBuildSettings
from banhammer.pairing.parent_context import ParentCounts
from banhammer.pairing.schemas import NON_EMPTY
from banhammer.pairing.settings import FoldPlan


class PairSamplingSchema(pa.DataFrameModel):
    """The sampling design of every pair: its stratum and the probability it was in the sample.

    One row for each distinct pair of `pairs.parquet`, the frozen pairs included. `source` is the
    stratum of the message: `random` for the frozen pool, `mined` for a message mined from the raw
    Discord files, or the name of an external set. `inclusion_probability` is the probability that
    the pair is in the final sample under the whole design (`pair_inclusion.py`); the weight of
    a pair in an evaluation is its inverse, self-normalised.
    """

    pair_id: str = pa.Field(unique=True, str_length=NON_EMPTY)
    source: str = pa.Field(isin=[source.value for source in EnrichmentSource])
    inclusion_probability: float = pa.Field(gt=0, le=1)

    class Config:
        """Exactly the three columns, in this order: the evaluation reads them by name."""

        strict = True
        ordered = True


class MessageSourcesSchema(pa.DataFrameModel):
    """The stratum of every message of the enriched pool, frozen ones included (D44).

    `source` is `random` for a message of the frozen pool and otherwise the source the new message
    came from; `training_only` messages are in no fold and never tested.
    """

    message_id: str = pa.Field(unique=True, str_length=NON_EMPTY)
    source: str = pa.Field(isin=[source.value for source in EnrichmentSource])
    training_only: bool

    class Config:
        """Exactly these columns, in this order."""

        strict = True
        ordered = True


class EnrichmentCounts(BaseModel):
    """What the enrichment build added to the frozen pool: counts, never ids or text.

    `pairs_per_source` counts the distinct pairs of each source and `new_pair_share` the share of
    the tested pairs that are not frozen, to be compared with the target share. `messages_left_out`
    counts the new messages in no fold, by reason. `frozen_pair_rows` and `frozen_messages` are
    the sizes of the frozen artifacts the build kept untouched.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    frozen_messages: int
    frozen_pair_rows: int
    new_messages: dict[str, int]
    messages_left_out: dict[str, int]
    pairs_per_source: dict[str, int]
    new_pair_share: float
    training_only_pairs: int
    parents: ParentCounts


class EnrichmentManifest(BaseModel):
    """Provenance of one enrichment build: the seed, the plans, the pool and the pair counts.

    `weights` says that the inclusion probabilities of `pair_sampling.parquet`, and so the
    importance weights, are approximate (`docs/enrichment.md`).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int
    settings: EnrichmentBuildSettings
    frozen_plan: FoldPlan
    enriched_plan: FoldPlan
    pool: EnrichmentPoolCounts
    frozen_prefix: FrozenPrefix
    counts: EnrichmentCounts
    weights: str = WEIGHTS_APPROXIMATE_NOTE
