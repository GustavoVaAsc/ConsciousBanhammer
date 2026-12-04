"""The schema of the mining candidates and the manifest of a mining run (D44)."""

import pandera.polars as pa
import polars as pl
from pydantic import BaseModel, ConfigDict

from banhammer.core.constants import Language
from banhammer.messages.constants import MiningColumn, Tier
from banhammer.messages.mining_settings import TierSettings
from banhammer.messages.schemas import NON_EMPTY


class MiningCandidatesSchema(pa.DataFrameModel):
    """One row per candidate: a message with a tier, its signal scores and its draw (D44).

    Frozen-pool messages that fire a signal are listed too, with `in_pool` set: they are never
    selected, but their draw probability is the one the inclusion probability of their pairs
    needs. `stratum` is the channel-size stratum the pool sampler gives the message and
    `language` the language the pool's own identification gives it: only messages of English or
    Spanish are candidates, since only those can be in the pool.
    """

    message_id: str = pa.Field(unique=True, str_length=NON_EMPTY)
    channel_id: str = pa.Field(str_length=NON_EMPTY)
    language: str = pa.Field(isin=[language.value for language in Language])
    toxicity: float = pa.Field(ge=0, le=1)
    lexicon: float = pa.Field(ge=0, le=1)
    threat: float = pa.Field(ge=0, le=1)
    pii: float = pa.Field(ge=0, le=1)
    scam: float = pa.Field(ge=0, le=1)
    neighbour: float = pa.Field(ge=0, le=1)
    tier: str = pa.Field(isin=[tier.value for tier in Tier if tier is not Tier.NONE])
    in_pool: bool
    draw_probability: float = pa.Field(ge=0, le=1)
    selected: bool
    stratum: int = pa.Field(ge=0)

    class Config:
        """Strict columns, so no text can slip into the candidates."""

        strict = True

    @pa.dataframe_check
    @classmethod
    def only_outside_messages_are_selected(cls, data: pa.PolarsData) -> pl.LazyFrame:
        """A message of the frozen pool is never selected, and a selected one has a draw."""
        selected = pl.col(MiningColumn.SELECTED)
        return data.lazyframe.select(
            ~selected
            | (~pl.col(MiningColumn.IN_POOL) & (pl.col(MiningColumn.DRAW_PROBABILITY) > 0))
        )


class StratumLanguageCount(BaseModel):
    """The eligible messages of one channel-size stratum that identification gives a language."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    stratum: int
    language: str
    eligible: int


class ChunkStats(BaseModel):
    """What one scored chunk contributes to the manifest: counts only.

    `scored` is the number of English or Spanish messages the signals saw, `minor_excluded` the
    number the minors guard dropped and `eligible` the messages of the chunk per stratum and
    language, which the inclusion probability of the random stratum needs.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    index: int
    seen: int
    scored: int
    minor_excluded: int
    eligible: tuple[StratumLanguageCount, ...]


class TierCounts(BaseModel):
    """The counts of one tier: candidates, candidates outside the pool, drawn, and `p_k`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    candidates: int
    population: int
    drawn: int
    draw_probability: float


class MiningManifest(BaseModel):
    """Provenance of one mining run: what was scored and dropped, and what each tier drew.

    `seen` is the number of eligible raw messages, `scored` the number of those in English or
    Spanish that the signals saw and `minor_excluded` the number the minors guard dropped
    (counted, never written out). `eligible` counts the eligible messages per channel-size
    stratum and identified language: the denominators of the inclusion probability of the random
    stratum (D44). The lexicon and the scam lists are recorded by their sizes only: HurtLex is
    never shipped.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int
    toxicity_model: str
    toxicity_revision: str
    lexicon_terms: int
    scam_domains: int
    seed_positives: int
    seen: int
    scored: int
    minor_excluded: int
    eligible: tuple[StratumLanguageCount, ...]
    tiers_settings: TierSettings
    tiers: dict[str, TierCounts]
