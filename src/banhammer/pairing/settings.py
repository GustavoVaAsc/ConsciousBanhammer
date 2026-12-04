"""The `pairing` section of `params.yaml` (S3): outer folds, pair sampling and tolerances (D42).

The section is read through one view per stage (`PairingBuildSettings`, `InvariantSettings`), so
DVC reruns a stage only when a key it reads changes (H7). The random seed is `core.seed`; the
streams that draw from it are named in `constants.py`.
"""

from pathlib import Path
from typing import Self

from pydantic import ConfigDict, Field, model_validator

from banhammer.core.settings import SettingsModel
from banhammer.pairing.constants import MIN_FOLDS


class FoldPlan(SettingsModel):
    """The keys both stage views read: the outer folds and the quota of pairs of a ruleset.

    `outer_folds` is the number of ruleset cross-validation folds (D42: 5): every ruleset is held
    out in exactly one, and the channels are dealt into the same folds. A ruleset is paired with
    `messages_per_ruleset` messages (proposal 4.6: 200 to 500) in all. The held-out claims rest on
    the fold that holds a ruleset out, so `heldout_messages_per_ruleset` of them come from the
    channels of that fold, at least the even share, and the rest are split evenly over the other
    folds.
    """

    outer_folds: int = Field(ge=MIN_FOLDS)
    messages_per_ruleset: int = Field(gt=0)
    heldout_messages_per_ruleset: int = Field(gt=0)

    @model_validator(mode="after")
    def _quota_splits_over_the_folds(self) -> Self:
        if self.heldout_messages_per_ruleset * self.outer_folds < self.messages_per_ruleset:
            message = (
                f"heldout_messages_per_ruleset {self.heldout_messages_per_ruleset} is below the "
                f"even share of messages_per_ruleset {self.messages_per_ruleset} over "
                f"outer_folds {self.outer_folds}"
            )
            raise ValueError(message)
        rest = self.messages_per_ruleset - self.heldout_messages_per_ruleset
        if rest < 0 or rest % (self.outer_folds - 1):
            message = (
                f"messages_per_ruleset {self.messages_per_ruleset} minus "
                f"heldout_messages_per_ruleset {self.heldout_messages_per_ruleset} must be "
                f"non-negative and divide evenly over the {self.outer_folds - 1} other folds"
            )
            raise ValueError(message)
        return self

    @property
    def messages_per_other_fold(self) -> int:
        """The messages of each fold that does not hold the ruleset out that it is paired with."""
        rest = self.messages_per_ruleset - self.heldout_messages_per_ruleset
        return rest // (self.outer_folds - 1)

    def quota(self, ruleset_fold: int, message_fold: int) -> int:
        """The pairs a ruleset held out in `ruleset_fold` has in the channels of `message_fold`."""
        if ruleset_fold == message_fold:
            return self.heldout_messages_per_ruleset
        return self.messages_per_other_fold


class PairingLocationSettings(SettingsModel):
    """The one `pairing` key a downstream stage reads: where the pairing artifacts are."""

    model_config = ConfigDict(extra="ignore")

    output_dir: Path


class PairingBuildSettings(FoldPlan):
    """The `pairing` keys the build stage reads: where it writes and how channels are dealt.

    `placement_tolerance` is the fraction of its target that a fold may exceed to take a channel
    whose duplicate groups it already holds, which cuts fewer groups (see `ChannelFoldAssigner`).
    """

    model_config = ConfigDict(extra="ignore")

    output_dir: Path
    placement_tolerance: float = Field(ge=0, le=1)


class InvariantSettings(FoldPlan):
    """The `pairing` keys the split invariant suite reads: the artifacts, the plan and tolerances.

    The suite checks the artifacts against the plan that built them (`outer_folds`,
    `messages_per_ruleset`), read here from `params.yaml` and not from the manifest the build
    wrote. A fold's test pair count may differ from the mean of the folds by at most
    `fold_size_tolerance` of that mean, and the Spanish share of the rulesets held out in a fold
    from the Spanish share of all rulesets by at most `fold_language_share_tolerance` (proposal
    4.2, D28, D42).
    """

    model_config = ConfigDict(extra="ignore")

    output_dir: Path
    fold_size_tolerance: float = Field(ge=0)
    fold_language_share_tolerance: float = Field(ge=0, le=1)


class PairingSettings(PairingBuildSettings, InvariantSettings):
    """The whole `pairing` section of `params.yaml`: the join of the two stage views."""

    model_config = ConfigDict(extra="forbid")
