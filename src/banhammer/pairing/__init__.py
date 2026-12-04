"""S3 pairing: the pairs of messages and rulesets, the outer folds and the split invariants.

`pairing` imports `core`, `rules` and `messages` (through their public exports), and not `labeling`:
the stage that wires it reads the command flags and hands over a `MessageExclusions`. Rulesets are
dealt into the outer folds in which each is held out, and channels into the same folds; a pair is
in the test set of the fold of its message and in the training set of the other folds but that of
its ruleset (D42). `PairBuildStage` and `InvariantStage` hold what the two DVC stages do; the entry
points that wire them are in `banhammer.stages`.
"""

from banhammer.pairing.build_stage import PairBuildStage
from banhammer.pairing.channel_fold_assigner import ChannelFoldAssigner
from banhammer.pairing.constants import (
    INVARIANTS_REPORT_FILE_NAME,
    MESSAGE_PARTITIONS_FILE_NAME,
    PAIRING_SECTION,
    PAIRS_FILE_NAME,
    PAIRS_MANIFEST_FILE_NAME,
    RULESET_PARTITIONS_FILE_NAME,
    SPLIT_INVARIANT_SUITE,
    Invariant,
    Role,
)
from banhammer.pairing.errors import (
    ArtifactError,
    ExclusionCoverageError,
    PairingError,
    PartitionError,
    QuotaError,
    SplitInvariantError,
)
from banhammer.pairing.exclusions import MessageExclusions
from banhammer.pairing.fold_roles import expand_roles
from banhammer.pairing.invariant_artifacts import PairingArtifacts
from banhammer.pairing.invariant_stage import InvariantReport, InvariantStage
from banhammer.pairing.invariants import SplitInvariantChecker
from banhammer.pairing.manifest import PairingCounts, PairsManifest
from banhammer.pairing.pair_builder import PairBuild, PairBuilder, PairingInputs
from banhammer.pairing.pair_sampler import PairSampler
from banhammer.pairing.parent_context import ParentContext, ParentCounts, resolve_parents
from banhammer.pairing.ruleset_fold_assigner import RulesetFoldAssigner, RulesetInfo
from banhammer.pairing.schemas import MessagePartitionsSchema, PairsSchema, RulesetPartitionsSchema
from banhammer.pairing.settings import (
    FoldPlan,
    InvariantSettings,
    PairingBuildSettings,
    PairingLocationSettings,
    PairingSettings,
)
from banhammer.pairing.sources import PairingSources
from banhammer.pairing.store import PairingStore

__all__ = [
    "INVARIANTS_REPORT_FILE_NAME",
    "MESSAGE_PARTITIONS_FILE_NAME",
    "PAIRING_SECTION",
    "PAIRS_FILE_NAME",
    "PAIRS_MANIFEST_FILE_NAME",
    "RULESET_PARTITIONS_FILE_NAME",
    "SPLIT_INVARIANT_SUITE",
    "ArtifactError",
    "ChannelFoldAssigner",
    "ExclusionCoverageError",
    "FoldPlan",
    "Invariant",
    "InvariantReport",
    "InvariantSettings",
    "InvariantStage",
    "MessageExclusions",
    "MessagePartitionsSchema",
    "PairBuild",
    "PairBuildStage",
    "PairBuilder",
    "PairSampler",
    "PairingArtifacts",
    "PairingBuildSettings",
    "PairingCounts",
    "PairingError",
    "PairingInputs",
    "PairingLocationSettings",
    "PairingSettings",
    "PairingSources",
    "PairingStore",
    "PairsManifest",
    "PairsSchema",
    "ParentContext",
    "ParentCounts",
    "PartitionError",
    "QuotaError",
    "Role",
    "RulesetFoldAssigner",
    "RulesetInfo",
    "RulesetPartitionsSchema",
    "SplitInvariantChecker",
    "SplitInvariantError",
    "expand_roles",
    "resolve_parents",
]
