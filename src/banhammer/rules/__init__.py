"""S1 rule corpus: atomic rule records, canonical clusters and the saturation curve (D15, D28).

`rules` imports only `core` and `embeddings`. A curator writes one YAML file per ruleset with
one record per atomic rule item; the stages validate them (atomize), find candidate pairs and
score mutual entailment (candidates), and cluster the rules with manual review of the unsettled
pairs and of clusters that fail the diameter check (canonicalize). `CrossEncoderEntailmentScorer`
is exported lazily, so importing this package does not import `sentence_transformers`. The
stage classes (`AtomizeStage`, `CandidateStage`, `CanonicalizeStage`) hold what the DVC stages
do; the entry points that wire them are in `banhammer.stages`.
"""

from importlib import import_module
from typing import TYPE_CHECKING

from banhammer.core.constants import Language
from banhammer.rules.atomize_stage import AtomizeStage
from banhammer.rules.candidate_stage import CandidateStage
from banhammer.rules.candidates import CandidateGenerator
from banhammer.rules.canonicalize_stage import CanonicalizeStage
from banhammer.rules.canonicalizer import CanonicalizationResult, Canonicalizer
from banhammer.rules.constants import (
    CANDIDATE_PAIRS_FILE_NAME,
    CANONICAL_CLUSTERS_FILE_NAME,
    ENTAILMENT_DECISIONS_FILE_NAME,
    ENTAILMENT_QUEUE_FILE_NAME,
    RULES_FILE_NAME,
    RULES_SECTION,
    RULESET_ID_PATTERN,
    RULESETS_FILE_NAME,
    SATURATION_CURVE_FILE_NAME,
    SPLIT_DECISIONS_FILE_NAME,
    SPLIT_QUEUE_FILE_NAME,
    ClusterResolution,
    PairOutcome,
    RuleType,
)
from banhammer.rules.corpus import RuleCorpus
from banhammer.rules.entailment import EntailmentScorer
from banhammer.rules.errors import (
    CanonicalizationError,
    EntailmentError,
    ReviewDecisionError,
    ReviewFileError,
    ReviewPendingError,
    RuleCorpusError,
    RulesError,
    RulesetFormatError,
    SchemaViolationError,
)
from banhammer.rules.loader import RuleCorpusLoader
from banhammer.rules.records import Cluster, RuleRecord, Ruleset, SaturationPoint, ScoredPair
from banhammer.rules.review import (
    EntailmentDecision,
    EntailmentReviewItem,
    ReviewDecisionChecker,
    ReviewDecisions,
    ReviewFiles,
    ReviewMember,
    ReviewQueueBuilder,
    SplitDecision,
    SplitReviewItem,
)
from banhammer.rules.saturation import SaturationCurveBuilder
from banhammer.rules.schemas import (
    CandidatePairsSchema,
    CanonicalClustersSchema,
    RulesetsSchema,
    RulesSchema,
    SaturationCurveSchema,
)
from banhammer.rules.settings import (
    AtomizeSettings,
    CandidateSettings,
    CanonicalizeSettings,
    NliSettings,
    RulesLocationSettings,
    RulesReviewSettings,
    RulesSettings,
)
from banhammer.rules.store import RulesStore

if TYPE_CHECKING:
    from banhammer.rules.cross_encoder_entailment_scorer import CrossEncoderEntailmentScorer

__all__ = [
    "CANDIDATE_PAIRS_FILE_NAME",
    "CANONICAL_CLUSTERS_FILE_NAME",
    "ENTAILMENT_DECISIONS_FILE_NAME",
    "ENTAILMENT_QUEUE_FILE_NAME",
    "RULESETS_FILE_NAME",
    "RULESET_ID_PATTERN",
    "RULES_FILE_NAME",
    "RULES_SECTION",
    "SATURATION_CURVE_FILE_NAME",
    "SPLIT_DECISIONS_FILE_NAME",
    "SPLIT_QUEUE_FILE_NAME",
    "AtomizeSettings",
    "AtomizeStage",
    "CandidateGenerator",
    "CandidatePairsSchema",
    "CandidateSettings",
    "CandidateStage",
    "CanonicalClustersSchema",
    "CanonicalizationError",
    "CanonicalizationResult",
    "CanonicalizeSettings",
    "CanonicalizeStage",
    "Canonicalizer",
    "Cluster",
    "ClusterResolution",
    "CrossEncoderEntailmentScorer",
    "EntailmentDecision",
    "EntailmentError",
    "EntailmentReviewItem",
    "EntailmentScorer",
    "Language",
    "NliSettings",
    "PairOutcome",
    "ReviewDecisionChecker",
    "ReviewDecisionError",
    "ReviewDecisions",
    "ReviewFileError",
    "ReviewFiles",
    "ReviewMember",
    "ReviewPendingError",
    "ReviewQueueBuilder",
    "RuleCorpus",
    "RuleCorpusError",
    "RuleCorpusLoader",
    "RuleRecord",
    "RuleType",
    "RulesError",
    "RulesLocationSettings",
    "RulesReviewSettings",
    "RulesSchema",
    "RulesSettings",
    "RulesStore",
    "Ruleset",
    "RulesetFormatError",
    "RulesetsSchema",
    "SaturationCurveBuilder",
    "SaturationCurveSchema",
    "SaturationPoint",
    "SchemaViolationError",
    "ScoredPair",
    "SplitDecision",
    "SplitReviewItem",
]

_LAZY_BACKEND = "CrossEncoderEntailmentScorer"
_BACKEND_MODULE = "banhammer.rules.cross_encoder_entailment_scorer"


def __getattr__(name: str) -> object:
    """Import `CrossEncoderEntailmentScorer` on first access (PEP 562)."""
    if name == _LAZY_BACKEND:
        return getattr(import_module(_BACKEND_MODULE), name)
    message = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(message)
