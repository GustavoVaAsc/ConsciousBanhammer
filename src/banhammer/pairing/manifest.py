"""The manifest written next to the pairing artifacts: seed, parameters and counts (4.6)."""

from pydantic import BaseModel, ConfigDict

from banhammer.pairing.parent_context import ParentCounts
from banhammer.pairing.settings import PairingBuildSettings


class PairingCounts(BaseModel):
    """What the build did: rulesets, messages and pairs per fold, and how the parents were found.

    `held_out` lists the rulesets held out in each fold. `messages_per_fold` counts the messages
    dealt to each fold. `left_out_group_cut`, per language, counts the messages cut out of a
    duplicate group that straddled folds, and `left_out_command_only`, per language, the pool
    messages the command filter classed `command_only`, which are excluded before the channels
    are dealt and so are in no fold. `test_pairs_per_fold` and `train_pairs_per_fold` count the
    pair rows of each fold by role. `pairs_per_ruleset` counts the distinct pairs of each
    ruleset.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    rulesets_per_fold: dict[int, int]
    held_out: dict[int, tuple[str, ...]]
    channels: int
    messages_per_fold: dict[int, int]
    left_out_group_cut: dict[str, int]
    left_out_command_only: dict[str, int]
    test_pairs_per_fold: dict[int, int]
    train_pairs_per_fold: dict[int, int]
    pairs_per_ruleset: dict[str, int]
    parents: ParentCounts


class PairsManifest(BaseModel):
    """Provenance of one pairing build: the seed, the parameters it read and its counts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int
    settings: PairingBuildSettings
    counts: PairingCounts
