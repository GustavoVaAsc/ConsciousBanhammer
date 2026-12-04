"""S2 message pool: ingest, language identification, deduplication and sampling.

`messages` imports only `core` and `embeddings`. `IngestStage` and `BuildStage` hold what the two
DVC stages do; the entry points that wire them are in `banhammer.stages`.
"""

from banhammer.messages.build_stage import BuildStage
from banhammer.messages.calibration import CalibrationSetBuilder
from banhammer.messages.constants import (
    CALIBRATION_FILE_NAME,
    DISCORD_ID_PREFIX,
    ID_SEPARATOR,
    INGEST_REPORT_FILE_NAME,
    MANIFEST_FILE_NAME,
    MESSAGES_FILE_NAME,
    MESSAGES_SECTION,
    OPAQUE_ID_HEX_CHARS,
    RAW_MESSAGES_FILE_NAME,
    ContextSource,
    DropReason,
)
from banhammer.messages.discord_unveiled_adapter import DiscordUnveiledAdapter
from banhammer.messages.duplicate_groups import DuplicateGrouper, DuplicateGroups, EdgeCounts
from banhammer.messages.errors import (
    DeduplicationError,
    LanguageDetectionError,
    MessageSchemaError,
    SamplingError,
    ServerSelectionError,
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
    SamplingSettings,
    SelectionSettings,
    SourceSettings,
)
from banhammer.messages.source_adapter import SourceAdapter
from banhammer.messages.source_download import disable_xet, download_source
from banhammer.messages.source_fetcher import FetchedSource, SourceFetcher
from banhammer.messages.source_listing import list_file_sizes
from banhammer.messages.store import MessageStore
from banhammer.messages.translation_candidates import TranslationCandidateFinder

__all__ = [
    "CALIBRATION_FILE_NAME",
    "DISCORD_ID_PREFIX",
    "ID_SEPARATOR",
    "INGEST_REPORT_FILE_NAME",
    "MANIFEST_FILE_NAME",
    "MESSAGES_FILE_NAME",
    "MESSAGES_SECTION",
    "OPAQUE_ID_HEX_CHARS",
    "RAW_MESSAGES_FILE_NAME",
    "BuildSettings",
    "BuildStage",
    "CalibrationSetBuilder",
    "CalibrationSettings",
    "ChannelSampler",
    "ContextSource",
    "DedupSettings",
    "DeduplicationError",
    "DiscordUnveiledAdapter",
    "DropReason",
    "DuplicateGrouper",
    "DuplicateGroups",
    "EdgeCounts",
    "FetchedSource",
    "IngestReport",
    "IngestSettings",
    "IngestStage",
    "LanguageDetectionError",
    "LanguageDetector",
    "LanguageFilter",
    "LanguageResult",
    "LanguageSettings",
    "LanguageShare",
    "LinguaLanguageDetector",
    "MessagePoolBuilder",
    "MessageSchemaError",
    "MessageStore",
    "MessagesLocationSettings",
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
    "SelectedServer",
    "SelectionSettings",
    "ServerRecord",
    "ServerSelectionError",
    "ServerSelector",
    "SourceAdapter",
    "SourceDownloadError",
    "SourceFetcher",
    "SourceFormatError",
    "SourceSettings",
    "TranslationCandidateFinder",
    "disable_xet",
    "download_source",
    "list_file_sizes",
    "read_server_index",
    "shingles",
    "validate_frame",
    "validate_lazy_data",
]
