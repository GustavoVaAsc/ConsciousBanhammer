"""S2 message pool: ingest, language identification, deduplication and sampling.

`messages` imports only `core` and `embeddings`. `IngestStage` and `BuildStage` hold what the two
DVC stages do; the entry points that wire them are in `banhammer.stages`. `MiningStage` and
`ExternalStage` (D44) draw the mined and external messages that enrich the pool, and
`EnrichedPoolBuilder` makes them rows that can join it. `MinorSexualGuard` keeps sexual content
involving minors out of the mined and external messages, and `guard_version` identifies its
patterns for the mining checkpoints. `TextScreen` runs the guard and the pattern signals over a
pool of worker processes (`ScreeningSettings`), with the same flags and scores as one process.
`TransformersToxicityScorer` is exported lazily, so importing this package does not import
`transformers`.
"""

from importlib import import_module
from typing import TYPE_CHECKING

from banhammer.messages.build_stage import BuildStage
from banhammer.messages.calibration import CalibrationSetBuilder
from banhammer.messages.channel_strata import CHANNEL_SIZE, channel_strata
from banhammer.messages.constants import (
    CALIBRATION_FILE_NAME,
    CLANDESTINO_RATING_FIELD,
    DISCORD_ID_PREFIX,
    EXTERNAL_MANIFEST_FILE_NAME,
    EXTERNAL_MESSAGES_FILE_NAME,
    EXTERNAL_SECTION,
    EXTERNAL_SELECTION_STREAM,
    ID_SEPARATOR,
    INGEST_REPORT_FILE_NAME,
    MANIFEST_FILE_NAME,
    MESSAGES_FILE_NAME,
    MESSAGES_SECTION,
    MINED_MESSAGES_FILE_NAME,
    MINING_CANDIDATES_FILE_NAME,
    MINING_MANIFEST_FILE_NAME,
    MINING_SECTION,
    MINING_SELECTION_STREAM,
    OPAQUE_ID_HEX_CHARS,
    RAW_MESSAGES_FILE_NAME,
    ContextSource,
    DropReason,
    EnrichedColumn,
    EnrichmentSource,
    ExternalSet,
    HurtlexLevel,
    MiningColumn,
    Signal,
    Tier,
)
from banhammer.messages.discord_unveiled_adapter import DiscordUnveiledAdapter
from banhammer.messages.duplicate_groups import DuplicateGrouper, DuplicateGroups, EdgeCounts
from banhammer.messages.eligible_messages import human_messages
from banhammer.messages.enrichment_pool import (
    EnrichedPoolBuilder,
    EnrichmentPoolCounts,
    NewMessages,
)
from banhammer.messages.errors import (
    DeduplicationError,
    ExternalSetError,
    IdsOnlyFileError,
    LanguageDetectionError,
    MessageSchemaError,
    MiningError,
    MinorContentError,
    SamplingError,
    ScreeningError,
    ServerSelectionError,
    SourceDownloadError,
    SourceFormatError,
)
from banhammer.messages.external_adapter import ExternalSetAdapter
from banhammer.messages.external_download import ExternalDownloader
from banhammer.messages.external_records import (
    ExternalManifest,
    ExternalMessagesSchema,
    FileProvenance,
    SetProvenance,
)
from banhammer.messages.external_sampler import ExternalSampler
from banhammer.messages.external_settings import (
    AnnotatorMajority,
    DownloadLimits,
    ExternalColumns,
    ExternalDrawSettings,
    ExternalFile,
    ExternalLocationSettings,
    ExternalSetSettings,
    ExternalSettings,
)
from banhammer.messages.external_stage import ExternalStage, ExternalStore
from banhammer.messages.ingest_stage import IngestStage
from banhammer.messages.language import (
    LanguageDetector,
    LanguageFilter,
    LanguageResult,
    LinguaLanguageDetector,
)
from banhammer.messages.manifest import IngestReport, MessagesManifest, PoolCounts
from banhammer.messages.mining_design import DesignedCandidates, MiningDesign
from banhammer.messages.mining_fingerprint import guard_version, mining_run_fingerprint
from banhammer.messages.mining_lexicon import LexiconLoader
from banhammer.messages.mining_miner import MessageMiner, MinedChunk, TierRule
from banhammer.messages.mining_records import (
    ChunkStats,
    MiningCandidatesSchema,
    MiningManifest,
    StratumLanguageCount,
    TierCounts,
)
from banhammer.messages.mining_scam import ScamDomainLoader, ScamDomains
from banhammer.messages.mining_seeds import SeedEmbedder, SeedIdReader
from banhammer.messages.mining_settings import (
    LexiconSettings,
    MiningLocationSettings,
    MiningPoolSettings,
    MiningSettings,
    NeighbourSettings,
    PinnedFile,
    ScamSettings,
    StrataSettings,
    TierSettings,
    ToxicitySettings,
)
from banhammer.messages.mining_signals import (
    LexiconSignal,
    MiningSignal,
    MinorSexualGuard,
    NeighbourSignal,
    PatternSignal,
    ScamSignal,
    TextBatch,
    ToxicitySignal,
)
from banhammer.messages.mining_stage import MiningProvenance, MiningStage
from banhammer.messages.mining_store import MiningStore
from banhammer.messages.near_duplicates import NearDuplicateFinder, NearDuplicates, shingles
from banhammer.messages.pool_builder import MessagePoolBuilder, PoolBuild, Provenance
from banhammer.messages.sampling import ChannelSampler, SampleResult
from banhammer.messages.schemas import (
    MessagesSchema,
    RawMessageSchema,
    validate_frame,
    validate_lazy_data,
)
from banhammer.messages.screening_settings import ScreeningSettings
from banhammer.messages.server_index import ServerRecord, read_server_index
from banhammer.messages.server_selection import SelectedServer, ServerSelector
from banhammer.messages.settings import (
    BuildSettings,
    CalibrationSettings,
    DedupSettings,
    IngestSettings,
    LanguageSettings,
    LanguageShare,
    MessagesLocationSettings,
    MessagesSettings,
    PoolEnrichmentSettings,
    SamplingSettings,
    SelectionSettings,
    SourceSettings,
)
from banhammer.messages.source_adapter import SourceAdapter
from banhammer.messages.source_download import disable_xet, download_source
from banhammer.messages.source_fetcher import FetchedSource, SourceFetcher
from banhammer.messages.source_listing import list_file_sizes
from banhammer.messages.store import MessageStore
from banhammer.messages.text_screen import ScreenedTexts, ScreenKit, TextScreen
from banhammer.messages.toxicity_scorer import ToxicityScorer
from banhammer.messages.translation_candidates import TranslationCandidateFinder

if TYPE_CHECKING:
    from banhammer.messages.toxicity_scorer import TransformersToxicityScorer

__all__ = [
    "CALIBRATION_FILE_NAME",
    "CHANNEL_SIZE",
    "CLANDESTINO_RATING_FIELD",
    "DISCORD_ID_PREFIX",
    "EXTERNAL_MANIFEST_FILE_NAME",
    "EXTERNAL_MESSAGES_FILE_NAME",
    "EXTERNAL_SECTION",
    "EXTERNAL_SELECTION_STREAM",
    "ID_SEPARATOR",
    "INGEST_REPORT_FILE_NAME",
    "MANIFEST_FILE_NAME",
    "MESSAGES_FILE_NAME",
    "MESSAGES_SECTION",
    "MINED_MESSAGES_FILE_NAME",
    "MINING_CANDIDATES_FILE_NAME",
    "MINING_MANIFEST_FILE_NAME",
    "MINING_SECTION",
    "MINING_SELECTION_STREAM",
    "OPAQUE_ID_HEX_CHARS",
    "RAW_MESSAGES_FILE_NAME",
    "AnnotatorMajority",
    "BuildSettings",
    "BuildStage",
    "CalibrationSetBuilder",
    "CalibrationSettings",
    "ChannelSampler",
    "ChunkStats",
    "ContextSource",
    "DedupSettings",
    "DeduplicationError",
    "DesignedCandidates",
    "DiscordUnveiledAdapter",
    "DownloadLimits",
    "DropReason",
    "DuplicateGrouper",
    "DuplicateGroups",
    "EdgeCounts",
    "EnrichedColumn",
    "EnrichedPoolBuilder",
    "EnrichmentPoolCounts",
    "EnrichmentSource",
    "ExternalColumns",
    "ExternalDownloader",
    "ExternalDrawSettings",
    "ExternalFile",
    "ExternalLocationSettings",
    "ExternalManifest",
    "ExternalMessagesSchema",
    "ExternalSampler",
    "ExternalSet",
    "ExternalSetAdapter",
    "ExternalSetError",
    "ExternalSetSettings",
    "ExternalSettings",
    "ExternalStage",
    "ExternalStore",
    "FetchedSource",
    "FileProvenance",
    "HurtlexLevel",
    "IdsOnlyFileError",
    "IngestReport",
    "IngestSettings",
    "IngestStage",
    "LanguageDetectionError",
    "LanguageDetector",
    "LanguageFilter",
    "LanguageResult",
    "LanguageSettings",
    "LanguageShare",
    "LexiconLoader",
    "LexiconSettings",
    "LexiconSignal",
    "LinguaLanguageDetector",
    "MessageMiner",
    "MessagePoolBuilder",
    "MessageSchemaError",
    "MessageStore",
    "MessagesLocationSettings",
    "MessagesManifest",
    "MessagesSchema",
    "MessagesSettings",
    "MinedChunk",
    "MiningCandidatesSchema",
    "MiningColumn",
    "MiningDesign",
    "MiningError",
    "MiningLocationSettings",
    "MiningManifest",
    "MiningPoolSettings",
    "MiningProvenance",
    "MiningSettings",
    "MiningSignal",
    "MiningStage",
    "MiningStore",
    "MinorContentError",
    "MinorSexualGuard",
    "NearDuplicateFinder",
    "NearDuplicates",
    "NeighbourSettings",
    "NeighbourSignal",
    "NewMessages",
    "PatternSignal",
    "PinnedFile",
    "PoolBuild",
    "PoolCounts",
    "PoolEnrichmentSettings",
    "Provenance",
    "RawMessageSchema",
    "SampleResult",
    "SamplingError",
    "SamplingSettings",
    "ScamDomainLoader",
    "ScamDomains",
    "ScamSettings",
    "ScamSignal",
    "ScreenKit",
    "ScreenedTexts",
    "ScreeningError",
    "ScreeningSettings",
    "SeedEmbedder",
    "SeedIdReader",
    "SelectedServer",
    "SelectionSettings",
    "ServerRecord",
    "ServerSelectionError",
    "ServerSelector",
    "SetProvenance",
    "Signal",
    "SourceAdapter",
    "SourceDownloadError",
    "SourceFetcher",
    "SourceFormatError",
    "SourceSettings",
    "StrataSettings",
    "StratumLanguageCount",
    "TextBatch",
    "TextScreen",
    "Tier",
    "TierCounts",
    "TierRule",
    "TierSettings",
    "ToxicityScorer",
    "ToxicitySettings",
    "ToxicitySignal",
    "TransformersToxicityScorer",
    "TranslationCandidateFinder",
    "channel_strata",
    "disable_xet",
    "download_source",
    "guard_version",
    "human_messages",
    "list_file_sizes",
    "mining_run_fingerprint",
    "read_server_index",
    "shingles",
    "validate_frame",
    "validate_lazy_data",
]

_LAZY_SCORER = "TransformersToxicityScorer"
_SCORER_MODULE = "banhammer.messages.toxicity_scorer"


def __getattr__(name: str) -> object:
    """Import `TransformersToxicityScorer` on first access (PEP 562)."""
    if name == _LAZY_SCORER:
        return getattr(import_module(_SCORER_MODULE), name)
    message = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(message)
