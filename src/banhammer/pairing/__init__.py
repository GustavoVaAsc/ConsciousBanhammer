"""S3 pairing: the pairs of messages and rulesets, the grouped folds and the split invariants.

`pairing` imports `core`, `rules` and `messages` (through their public exports), and not `labeling`:
the stage that wires it reads the command flags and hands over a `MessageExclusions`. Each ruleset
is paired with messages of its own language from its own partition; the partitions are the fixed
`test` partition and the folds of grouped cross-validation (D11). `PairBuildStage` and
`InvariantStage` hold what the two DVC stages do; the entry points that wire them are in
`banhammer.stages`.
"""

from banhammer.pairing.build_stage import PairBuildStage
from banhammer.pairing.constants import (
    INVARIANTS_REPORT_FILE_NAME,
    MESSAGE_PARTITIONS_FILE_NAME,
    PAIRING_SECTION,
    PAIRS_FILE_NAME,
    PAIRS_MANIFEST_FILE_NAME,
    RULESET_PARTITIONS_FILE_NAME,
    SPLIT_INVARIANT_SUITE,
    Invariant,
)
from banhammer.pairing.errors import (
    ArtifactError,
    ExclusionCoverageError,
    PairingError,
    PartitionError,
    SplitInvariantError,
)
from banhammer.pairing.exclusions import MessageExclusions
from banhammer.pairing.invariant_artifacts import PairingArtifacts
from banhammer.pairing.invariant_stage import InvariantReport, InvariantStage
from banhammer.pairing.invariants import SplitInvariantChecker
from banhammer.pairing.manifest import PairingCounts, PairsManifest
from banhammer.pairing.message_partitioner import MessagePartitioner
from banhammer.pairing.pair_builder import PairBuild, PairBuilder, PairingInputs
from banhammer.pairing.pair_sampler import PairSampler
from banhammer.pairing.parent_context import ParentContext, ParentCounts, resolve_parents
from banhammer.pairing.ruleset_partitioner import (
    RulesetAssignment,
    RulesetInfo,
    RulesetPartitioner,
    partition_names,
)
from banhammer.pairing.schemas import MessagePartitionsSchema, PairsSchema, RulesetPartitionsSchema
from banhammer.pairing.settings import (
    HoldoutSettings,
    InvariantSettings,
    PairingBuildSettings,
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
    "ExclusionCoverageError",
    "HoldoutSettings",
    "Invariant",
    "InvariantReport",
    "InvariantSettings",
    "InvariantStage",
    "MessageExclusions",
    "MessagePartitioner",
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
    "PairingSettings",
    "PairingSources",
    "PairingStore",
    "PairsManifest",
    "PairsSchema",
    "ParentContext",
    "ParentCounts",
    "PartitionError",
    "RulesetAssignment",
    "RulesetInfo",
    "RulesetPartitioner",
    "RulesetPartitionsSchema",
    "SplitInvariantChecker",
    "SplitInvariantError",
    "partition_names",
    "resolve_parents",
]
