"""The `enrichment` section of `params.yaml` (D44): how many pairs are mined or external.

The section is read through one view per stage (`EnrichmentBuildSettings`,
`EnrichmentLocationSettings`, `EnrichmentPoolSettings`, `EnrichmentCommandsSettings`), so DVC
reruns a stage only when a key it reads changes (H7).
"""

from pathlib import Path

from pydantic import ConfigDict, Field

from banhammer.core.settings import SettingsModel
from banhammer.pairing.settings import FoldPlan


class EnrichmentCommandsSettings(SettingsModel):
    """The one `enrichment` key the command filter of the mined messages reads: where it writes."""

    model_config = ConfigDict(extra="ignore")

    commands_dir: Path


class EnrichmentLocationSettings(SettingsModel):
    """The one `enrichment` key a downstream stage reads: where the enriched pool is."""

    model_config = ConfigDict(extra="ignore")

    output_dir: Path


class EnrichmentPoolSettings(EnrichmentLocationSettings):
    """The `enrichment` keys a labelling stage reads: the enriched pool and the mined commands.

    `commands_dir` is where `enrichment_commands` wrote the stripped texts of the mined messages
    that are bot commands, which the stages read beside those of the frozen pool.
    """

    commands_dir: Path


class EnrichmentInvariantSettings(SettingsModel):
    """The `enrichment` keys the invariant suite of the enriched pool reads.

    `target_share` is the share of all the tested pairs that are mined or external: each ruleset
    gets, in each fold, `target_share / (1 - target_share)` times the pairs the frozen plan gives
    it there, rounded, so the enriched pairs have the shape of the frozen ones (D42) and about
    this share of the whole. `commands_dir` is where the command filter wrote the flags of the
    mined messages.
    """

    model_config = ConfigDict(extra="ignore")

    output_dir: Path
    commands_dir: Path
    target_share: float = Field(gt=0, lt=1)

    def enriched_plan(self, frozen: FoldPlan) -> FoldPlan:
        """The plan of the enriched pairs: the frozen quotas scaled to the target share."""
        ratio = self.target_share / (1 - self.target_share)
        heldout = max(1, round(frozen.heldout_messages_per_ruleset * ratio))
        other = max(1, round(frozen.messages_per_other_fold * ratio))
        return FoldPlan(
            outer_folds=frozen.outer_folds,
            messages_per_ruleset=heldout + other * (frozen.outer_folds - 1),
            heldout_messages_per_ruleset=heldout,
        )

    def combined_plan(self, frozen: FoldPlan) -> FoldPlan:
        """The plan the tested pairs of the enriched pool follow: frozen and enriched quotas."""
        enriched = self.enriched_plan(frozen)
        heldout = frozen.heldout_messages_per_ruleset + enriched.heldout_messages_per_ruleset
        other = frozen.messages_per_other_fold + enriched.messages_per_other_fold
        return FoldPlan(
            outer_folds=frozen.outer_folds,
            messages_per_ruleset=heldout + other * (frozen.outer_folds - 1),
            heldout_messages_per_ruleset=heldout,
        )


class EnrichmentBuildSettings(EnrichmentInvariantSettings):
    """The `enrichment` keys the build stage reads.

    `training_only_pairs_per_ruleset` is how many training-only pairs (the AI-generated rows) each
    ruleset of a language that has any is paired with; they are never tested and so not part of
    the share.
    """

    training_only_pairs_per_ruleset: int = Field(ge=0)


class EnrichmentSettings(EnrichmentBuildSettings):
    """The whole `enrichment` section of `params.yaml`."""

    model_config = ConfigDict(extra="forbid")
