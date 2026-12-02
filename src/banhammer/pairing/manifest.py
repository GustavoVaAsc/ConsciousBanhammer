"""The manifest written next to the pairing artifacts: seed, parameters and counts (4.6)."""

from pydantic import BaseModel, ConfigDict

from banhammer.pairing.parent_context import ParentCounts
from banhammer.pairing.settings import PairingBuildSettings


class PairingCounts(BaseModel):
    """What the build did: rulesets, messages and pairs per partition, the repair and the parents.

    `held_out` are the test rulesets; `holdout_swaps` the swaps the new-cluster repair made and
    `holdout_without_new_cluster` the held-out rulesets it could not fix (the invariant suite
    fails on any). `messages_per_partition` counts the messages assigned to each partition.
    `left_out_no_ruleset` and `left_out_group_cut`, per language, count the messages assigned to
    none: those whose partition has no ruleset of their language, and those cut out of a
    duplicate group that straddled partitions. `left_out_command_only`, per language, counts the
    pool messages the command filter classed `command_only`, which are excluded before the
    channels are dealt and so are in no partition. `pair_shortfall` is, per ruleset, how far below
    `messages_per_ruleset` its pairs stayed because its pool was too small.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    rulesets_per_partition: dict[str, int]
    held_out: tuple[str, ...]
    holdout_swaps: int
    holdout_without_new_cluster: tuple[str, ...]
    channels: int
    messages_per_partition: dict[str, int]
    left_out_no_ruleset: dict[str, int]
    left_out_group_cut: dict[str, int]
    left_out_command_only: dict[str, int]
    pairs_per_partition: dict[str, int]
    pairs_per_ruleset: dict[str, int]
    pair_shortfall: dict[str, int]
    parents: ParentCounts


class PairsManifest(BaseModel):
    """Provenance of one pairing build: the seed, the parameters it read and its counts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int
    settings: PairingBuildSettings
    counts: PairingCounts
