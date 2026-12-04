"""Stage "enrichment_mine": score the raw Discord messages and draw the mined messages (D44)."""

import logging
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass

import polars as pl

from banhammer.messages.channel_strata import CHANNEL_SIZE, channel_strata
from banhammer.messages.constants import (
    PROGRESS_LOG_EVERY_CHUNKS,
    Column,
    MiningColumn,
    Tier,
)
from banhammer.messages.eligible_messages import human_messages
from banhammer.messages.mining_checkpoints import ChunkCheckpoints
from banhammer.messages.mining_design import DRAWN_TIERS, DesignedCandidates, MiningDesign
from banhammer.messages.mining_miner import MessageMiner, MinedChunk
from banhammer.messages.mining_records import (
    MiningManifest,
    StratumLanguageCount,
    TierCounts,
)
from banhammer.messages.mining_settings import TierSettings, ToxicitySettings
from banhammer.messages.mining_store import MiningStore

logger = logging.getLogger(__name__)

SCORED_COLUMNS = (Column.MESSAGE_ID, Column.CHANNEL_ID, Column.TEXT)


@dataclass(frozen=True)
class MiningProvenance:
    """What the manifest records besides counts: the seed, the settings and the input sizes.

    `lexicon_terms`, `scam_domains` and `seed_positives` are the sizes of the three inputs the
    stage was given, never their contents. `fingerprint` identifies what decides a chunk's scores
    (the model, the hashes of the inputs, the thresholds and the chunk size), so the checkpoints
    of a run with other settings are never reused.
    """

    seed: int
    toxicity: ToxicitySettings
    tiers: TierSettings
    lexicon_terms: int
    scam_domains: int
    seed_positives: int
    fingerprint: str


class MiningStage:
    """Scores the eligible raw messages chunk by chunk, draws each tier and writes the result.

    The raw messages are read lazily and scored in chunks, so the 15.7 million rows are never
    in memory together; only the candidates, which are a small share, are. Each chunk is
    checkpointed, so an interrupted run resumes at the first chunk not done. The draw leaves out
    the messages of the frozen pool (`pool_ids`), which stay the random stratum.
    """

    def __init__(
        self,
        miner: MessageMiner,
        design: MiningDesign,
        store: MiningStore,
        provenance: MiningProvenance,
    ) -> None:
        """Mine with `miner`, draw with `design`, write to `store`, record `provenance`."""
        self._miner = miner
        self._design = design
        self._store = store
        self._checkpoints = ChunkCheckpoints(store.directory, provenance.fingerprint)
        self._provenance = provenance

    def run(
        self, raw: pl.LazyFrame, pool_ids: pl.Series, strata: int, chunk_rows: int
    ) -> MiningManifest:
        """Mine `raw` and write the candidates, the mined messages and the manifest.

        `pool_ids` are the message ids of the frozen pool, `strata` the number of channel-size
        strata of the pool sampler and `chunk_rows` the messages scored at a time.
        """
        humans = human_messages(raw)
        chunks = list(self._chunks(humans, strata, chunk_rows))
        designed = self._design.draw(self._candidates(chunks), pool_ids)
        candidates = designed.candidates
        mined = raw.filter(pl.col(Column.MESSAGE_ID).is_in(self._selected(candidates).implode()))
        selected = mined.collect()
        self._miner.refuse_flagged(selected[Column.TEXT])
        self._store.write_mined(selected)
        self._store.write_candidates(candidates)
        manifest = self._manifest(chunks, candidates, designed)
        self._store.write_manifest(manifest)
        logger.info(
            "mined %d messages from %d candidates of %d scored, %d dropped by the minors guard",
            sum(designed.drawn.values()),
            candidates.height,
            manifest.scored,
            manifest.minor_excluded,
        )
        return manifest

    def _chunks(self, humans: pl.LazyFrame, strata: int, chunk_rows: int) -> Iterator[MinedChunk]:
        sizes = (
            humans.group_by(Column.CHANNEL_ID)
            .agg(pl.len().alias(CHANNEL_SIZE))
            .collect(engine="streaming")
        )
        table = channel_strata(sizes, strata)
        done = self._checkpoints.prepare()
        logger.info("mining: %d chunks already done", done)
        batches = humans.select(*SCORED_COLUMNS).collect_batches(
            chunk_size=chunk_rows, maintain_order=True
        )
        seen = 0
        for index, batch in enumerate(batches):
            chunk = self._checkpoints.read(index) or self._score(index, batch, table)
            seen += chunk.stats.seen
            if (index + 1) % PROGRESS_LOG_EVERY_CHUNKS == 0:
                logger.info("mining: %d chunks, %d messages seen", index + 1, seen)
            yield chunk

    def _score(self, index: int, batch: pl.DataFrame, table: pl.DataFrame) -> MinedChunk:
        located = batch.join(table, on=Column.CHANNEL_ID, how="left", maintain_order="left")
        chunk = self._miner.mine(index, located)
        self._checkpoints.write(chunk)
        return chunk

    def _candidates(self, chunks: list[MinedChunk]) -> pl.DataFrame:
        if chunks:
            return pl.concat([chunk.candidates for chunk in chunks])
        empty = pl.DataFrame(
            schema={**dict.fromkeys(SCORED_COLUMNS, pl.String), Column.STRATUM: pl.Int64}
        )
        return self._miner.mine(0, empty).candidates

    @staticmethod
    def _selected(candidates: pl.DataFrame) -> pl.Series:
        return candidates.filter(pl.col(MiningColumn.SELECTED))[Column.MESSAGE_ID]

    def _manifest(
        self, chunks: list[MinedChunk], candidates: pl.DataFrame, designed: DesignedCandidates
    ) -> MiningManifest:
        provenance = self._provenance
        return MiningManifest(
            seed=provenance.seed,
            toxicity_model=provenance.toxicity.model,
            toxicity_revision=provenance.toxicity.revision,
            lexicon_terms=provenance.lexicon_terms,
            scam_domains=provenance.scam_domains,
            seed_positives=provenance.seed_positives,
            seen=sum(chunk.stats.seen for chunk in chunks),
            scored=sum(chunk.stats.scored for chunk in chunks),
            minor_excluded=sum(chunk.stats.minor_excluded for chunk in chunks),
            eligible=_merge_eligible(chunks),
            tiers_settings=provenance.tiers,
            tiers={
                tier.value: self._tier_counts(tier, candidates, designed) for tier in DRAWN_TIERS
            },
        )

    @staticmethod
    def _tier_counts(
        tier: Tier, candidates: pl.DataFrame, designed: DesignedCandidates
    ) -> TierCounts:
        in_tier = candidates.filter(pl.col(MiningColumn.TIER) == tier.value)
        probability = in_tier[MiningColumn.DRAW_PROBABILITY].max()
        return TierCounts(
            candidates=in_tier.height,
            population=designed.population[tier],
            drawn=designed.drawn[tier],
            draw_probability=float(probability) if isinstance(probability, float) else 0.0,
        )


def _merge_eligible(chunks: list[MinedChunk]) -> tuple[StratumLanguageCount, ...]:
    totals: Counter[tuple[int, str]] = Counter()
    for chunk in chunks:
        for cell in chunk.stats.eligible:
            totals[cell.stratum, cell.language] += cell.eligible
    return tuple(
        StratumLanguageCount(stratum=stratum, language=language, eligible=eligible)
        for (stratum, language), eligible in sorted(totals.items())
    )
