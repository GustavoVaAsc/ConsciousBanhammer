"""The counts of an enrichment build: the pairing manifest of the enriched pool and its extras."""

from dataclasses import dataclass

import polars as pl

from banhammer.messages import EnrichedColumn
from banhammer.pairing.constants import Column, LeftOutReason, Role
from banhammer.pairing.enrichment_records import EnrichmentCounts
from banhammer.pairing.manifest import PairingCounts, PairsManifest
from banhammer.pairing.pair_builder import count_by_fold, count_by_name, left_out
from banhammer.pairing.parent_context import ParentCounts


@dataclass(frozen=True)
class EnrichedFrames:
    """The frames of an enriched pool that the counts are taken from.

    `partitions` and `pairs` are those of the whole pool, frozen rows included, `new_partitions`
    those of the new messages only, `sampling` the `pair_sampling` frame, and `parents` how the
    parents of the new messages were found.
    """

    partitions: pl.DataFrame
    new_partitions: pl.DataFrame
    pairs: pl.DataFrame
    sampling: pl.DataFrame
    parents: ParentCounts


class EnrichmentSummary:
    """Counts what the enriched pool holds, from the frames of the build."""

    def __init__(self, frozen_manifest: PairsManifest) -> None:
        """Start from the manifest of the frozen pairing build, whose settings carry over."""
        self._frozen = frozen_manifest

    def pairing_manifest(self, frames: EnrichedFrames) -> PairsManifest:
        """The manifest of the pairing artifacts of the enriched pool."""
        counts = self._frozen.counts
        partitions, pairs = frames.partitions, frames.pairs
        by_role = {role: pairs.filter(pl.col(Column.ROLE) == role.value) for role in Role}
        return PairsManifest(
            seed=self._frozen.seed,
            settings=self._frozen.settings,
            counts=PairingCounts(
                rulesets_per_fold=counts.rulesets_per_fold,
                held_out=counts.held_out,
                channels=partitions[Column.CHANNEL_ID].n_unique(),
                messages_per_fold=count_by_fold(partitions),
                left_out_group_cut=left_out(partitions, LeftOutReason.GROUP_CUT),
                left_out_command_only=left_out(partitions, LeftOutReason.COMMAND_ONLY),
                test_pairs_per_fold=count_by_fold(by_role[Role.TEST]),
                train_pairs_per_fold=count_by_fold(by_role[Role.TRAIN]),
                pairs_per_ruleset=count_by_name(
                    pairs.unique(subset=Column.PAIR_ID), Column.RULESET_ID
                ),
                parents=_sum_parents(counts.parents, frames.parents),
            ),
        )

    def counts(
        self, frozen_pairs: pl.DataFrame, new: pl.DataFrame, frames: EnrichedFrames
    ) -> EnrichmentCounts:
        """What the build added to the frozen pool: messages, pairs by source and the new share."""
        tested = frames.pairs.filter(pl.col(Column.ROLE) == Role.TEST.value)
        tested_ids = tested[Column.PAIR_ID].n_unique()
        frozen_tested = frozen_pairs.filter(pl.col(Column.ROLE) == Role.TEST.value)
        new_tested = tested_ids - frozen_tested[Column.PAIR_ID].n_unique()
        left = frames.new_partitions.filter(pl.col(Column.FOLD).is_null())
        return EnrichmentCounts(
            frozen_messages=frames.partitions.height - frames.new_partitions.height,
            frozen_pair_rows=frozen_pairs.height,
            new_messages=_tally(new[EnrichedColumn.ENRICHMENT_SOURCE]),
            messages_left_out=_tally(left[Column.LEFT_OUT_REASON]),
            pairs_per_source=_tally(frames.sampling[Column.SOURCE]),
            new_pair_share=new_tested / max(1, tested_ids),
            training_only_pairs=frames.sampling.height - tested_ids,
            parents=frames.parents,
        )


def _tally(values: pl.Series) -> dict[str, int]:
    counts = values.drop_nulls().value_counts()
    return dict(zip(counts[values.name], counts["count"], strict=True))


def _sum_parents(first: ParentCounts, second: ParentCounts) -> ParentCounts:
    totals = {field: value + getattr(second, field) for field, value in first.model_dump().items()}
    return ParentCounts.model_validate(totals)
