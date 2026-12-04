"""The enrichment build: the new messages and pairs added on top of the frozen ones (D44).

Nothing frozen is recomputed. The frozen messages, message partitions, ruleset partitions and
pairs are read as they are and come first in every output, row for row; the new rows follow. The
new messages are dealt into the folds the frozen dealing left (`EnrichmentFoldAssigner`) and paired
from streams of their own, so the draws of the frozen pairs cannot move.
"""

import logging
from dataclasses import dataclass

import polars as pl

from banhammer.core.seeding import Seeder
from banhammer.messages import EnrichmentPoolCounts, MinorSexualGuard
from banhammer.pairing.constants import Column
from banhammer.pairing.enrichment_dealer import EnrichmentFoldAssigner
from banhammer.pairing.enrichment_pairs import NewPairDrawer
from banhammer.pairing.enrichment_prefix import FrozenPrefix
from banhammer.pairing.enrichment_records import EnrichmentManifest
from banhammer.pairing.enrichment_sampling import SamplingDesign
from banhammer.pairing.enrichment_settings import EnrichmentBuildSettings
from banhammer.pairing.enrichment_summary import EnrichedFrames, EnrichmentSummary
from banhammer.pairing.manifest import PairsManifest
from banhammer.pairing.pair_builder import PAIRS_COLUMNS
from banhammer.pairing.pair_inclusion import DrawPlans, PairInclusion
from banhammer.pairing.parent_context import resolve_parents
from banhammer.pairing.settings import FoldPlan

logger = logging.getLogger(__name__)

PARTITION_INPUT = (
    Column.MESSAGE_ID,
    Column.CHANNEL_ID,
    Column.LANGUAGE,
    Column.DUP_GROUP_ID,
    Column.TRAINING_ONLY,
)
PAIR_KEYS = (Column.PAIR_ID, Column.RULESET_ID, Column.MESSAGE_ID)
SOURCE_COLUMNS = (Column.MESSAGE_ID, Column.SOURCE, Column.TRAINING_ONLY)


@dataclass(frozen=True)
class FrozenPool:
    """The artifacts of the frozen pool, read as they are.

    `messages` is the messages boundary with its text, `message_partitions`, `ruleset_partitions`
    and `pairs` the pairing artifacts, and `manifest` the pairing manifest. `eligible` has
    `stratum`, `language` and `eligible`, the messages the pool sampler could have taken in each
    channel-size stratum and language, and `draws` holds `message_id` and `draw_probability` of the
    frozen messages that fire a mining signal.
    """

    messages: pl.DataFrame
    message_partitions: pl.DataFrame
    ruleset_partitions: pl.DataFrame
    pairs: pl.DataFrame
    manifest: PairsManifest
    eligible: pl.DataFrame
    draws: pl.DataFrame


@dataclass(frozen=True)
class EnrichmentInputs:
    """What the build reads: the frozen pool, the new messages and their pool counts.

    `new` is `NewMessages.messages`, `pool` its counts, `raw` the raw messages, scanned for
    the parents that are in no pool, and `parent_guard` the minors guard that parent texts pass.
    """

    frozen: FrozenPool
    new: pl.DataFrame
    pool: EnrichmentPoolCounts
    raw: pl.LazyFrame
    parent_guard: MinorSexualGuard


@dataclass(frozen=True)
class EnrichmentBuild:
    """The enriched pool, frozen rows first: messages, pairing tables, sampling and manifests."""

    messages: pl.DataFrame
    message_partitions: pl.DataFrame
    ruleset_partitions: pl.DataFrame
    pairs: pl.DataFrame
    pair_sampling: pl.DataFrame
    message_sources: pl.DataFrame
    pairing_manifest: PairsManifest
    manifest: EnrichmentManifest


class EnrichmentBuilder:
    """Adds the new messages and their pairs to the frozen pool, and the sampling of every pair."""

    def __init__(
        self,
        settings: EnrichmentBuildSettings,
        frozen_plan: FoldPlan,
        placement_tolerance: float,
        seed: int,
    ) -> None:
        """Enrich as `settings` say, from the frozen plan and tolerance, with streams of `seed`."""
        self._settings = settings
        self._frozen_plan = FoldPlan(
            outer_folds=frozen_plan.outer_folds,
            messages_per_ruleset=frozen_plan.messages_per_ruleset,
            heldout_messages_per_ruleset=frozen_plan.heldout_messages_per_ruleset,
        )
        self._enriched_plan = settings.enriched_plan(frozen_plan)
        self._tolerance = placement_tolerance
        self._seed = seed
        self._drawer = NewPairDrawer(
            self._enriched_plan, settings.training_only_pairs_per_ruleset, Seeder(seed)
        )

    def build(self, inputs: EnrichmentInputs) -> EnrichmentBuild:
        """Deal, pair and weigh the new messages; the frozen rows come first and stay as they are.

        Raises:
            QuotaError: A fold lacks the new messages a ruleset's quota asks for.
        """
        frozen, new = inputs.frozen, inputs.new
        deal = EnrichmentFoldAssigner(self._frozen_plan.outer_folds, self._tolerance)
        new_partitions = deal.assign(frozen.message_partitions, new.select(*PARTITION_INPUT))
        partitions = pl.concat([frozen.message_partitions, new_partitions])
        messages = pl.concat([frozen.messages, new.select(*frozen.messages.columns)])
        drawn = self._drawer.draw(frozen.ruleset_partitions, new_partitions)
        context = resolve_parents(
            drawn.message_ids(), messages, inputs.raw, partitions, inputs.parent_guard
        )
        added = (
            self._drawer.roles(drawn, frozen.ruleset_partitions)
            .join(context.frame, on=Column.MESSAGE_ID, how="left", maintain_order="left")
            .select(*PAIRS_COLUMNS)
        )
        pairs = pl.concat([frozen.pairs, added])
        design = SamplingDesign(frozen.eligible, frozen.draws).table(
            frozen.messages, new, partitions
        )
        sampling = self._sampling(frozen, design, pairs)
        frames = EnrichedFrames(partitions, new_partitions, pairs, sampling, context.counts)
        summary = EnrichmentSummary(frozen.manifest)
        manifest = EnrichmentManifest(
            seed=self._seed,
            settings=self._settings,
            frozen_plan=self._frozen_plan,
            enriched_plan=self._enriched_plan,
            pool=inputs.pool,
            frozen_prefix=FrozenPrefix.of(
                {
                    "messages": frozen.messages,
                    "message_partitions": frozen.message_partitions,
                    "ruleset_partitions": frozen.ruleset_partitions,
                    "pairs": frozen.pairs,
                }
            ),
            counts=summary.counts(frozen.pairs, new, frames),
        )
        logger.info(
            "enriched pool: %d messages, %d new pairs, share of new tested pairs %.3f",
            messages.height,
            added.unique(subset=Column.PAIR_ID).height,
            manifest.counts.new_pair_share,
        )
        return EnrichmentBuild(
            messages,
            partitions,
            frozen.ruleset_partitions,
            pairs,
            sampling,
            design.select(*SOURCE_COLUMNS),
            summary.pairing_manifest(frames),
            manifest,
        )

    def _sampling(
        self, frozen: FrozenPool, design: pl.DataFrame, pairs: pl.DataFrame
    ) -> pl.DataFrame:
        plans = DrawPlans(
            self._frozen_plan, self._enriched_plan, self._settings.training_only_pairs_per_ruleset
        )
        return PairInclusion(plans).compute(
            pairs.select(*PAIR_KEYS).unique(subset=Column.PAIR_ID, maintain_order=True),
            design,
            frozen.ruleset_partitions,
        )
