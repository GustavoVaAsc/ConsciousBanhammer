"""S2 message pool: ingest, language identification, deduplication and sampling.

`messages` imports only `core` and `embeddings`. `IngestStage` and `BuildStage` hold what the two
DVC stages do; the entry points that wire them are in `banhammer.stages`.
"""

from banhammer.messages.build_stage import BuildStage
from banhammer.messages.calibration import CalibrationSetBuilder
from banhammer.messages.constants import (
    CALIBRATION_FILE_NAME,
    INGEST_REPORT_FILE_NAME,
    MANIFEST_FILE_NAME,
    MESSAGES_FILE_NAME,
    MESSAGES_SECTION,
    RAW_MESSAGES_FILE_NAME,
    DropReason,
)
from banhammer.messages.discord_adapter import DiscordDataAdapter
from banhammer.messages.duplicate_groups import DuplicateGrouper, DuplicateGroups, EdgeCounts
from banhammer.messages.errors import (
    DeduplicationError,
    LanguageDetectionError,
    MessageSchemaError,
    SamplingError,
    SourceDownloadError,
    SourceFormatError,
)
from banhammer.messages.ingest_stage import IngestStage
from banhammer.messages.language import (
    LanguageDetector,
    LanguageFilter,
    LanguageResult,
    LinguaLanguageDetector,
)
from banhammer.messages.manifest import IngestReport, MessagesManifest, PoolCounts
from banhammer.messages.near_duplicates import NearDuplicateFinder, NearDuplicates, shingles
from banhammer.messages.pool_builder import MessagePoolBuilder, PoolBuild, Provenance
from banhammer.messages.sampling import ChannelSampler, SampleResult
from banhammer.messages.schemas import (
    MessagesSchema,
    RawMessageSchema,
    validate_frame,
    validate_lazy_data,
)
from banhammer.messages.settings import (
    BuildSettings,
    CalibrationSettings,
    DedupSettings,
    IngestSettings,
    LanguageSettings,
    MessagesSettings,
    SamplingSettings,
    SourceColumns,
    SourceSettings,
)
from banhammer.messages.source_adapter import SourceAdapter
from banhammer.messages.source_download import download_source
from banhammer.messages.store import MessageStore
from banhammer.messages.translation_candidates import TranslationCandidateFinder

__all__ = [
    "CALIBRATION_FILE_NAME",
    "INGEST_REPORT_FILE_NAME",
    "MANIFEST_FILE_NAME",
    "MESSAGES_FILE_NAME",
    "MESSAGES_SECTION",
    "RAW_MESSAGES_FILE_NAME",
    "BuildSettings",
    "BuildStage",
    "CalibrationSetBuilder",
    "CalibrationSettings",
    "ChannelSampler",
    "DedupSettings",
    "DeduplicationError",
    "DiscordDataAdapter",
    "DropReason",
    "DuplicateGrouper",
    "DuplicateGroups",
    "EdgeCounts",
    "IngestReport",
    "IngestSettings",
    "IngestStage",
    "LanguageDetectionError",
    "LanguageDetector",
    "LanguageFilter",
    "LanguageResult",
    "LanguageSettings",
    "LinguaLanguageDetector",
    "MessagePoolBuilder",
    "MessageSchemaError",
    "MessageStore",
    "MessagesManifest",
    "MessagesSchema",
    "MessagesSettings",
    "NearDuplicateFinder",
    "NearDuplicates",
    "PoolBuild",
    "PoolCounts",
    "Provenance",
    "RawMessageSchema",
    "SampleResult",
    "SamplingError",
    "SamplingSettings",
    "SourceAdapter",
    "SourceColumns",
    "SourceDownloadError",
    "SourceFormatError",
    "SourceSettings",
    "TranslationCandidateFinder",
    "download_source",
    "shingles",
    "validate_frame",
    "validate_lazy_data",
]
