"""Fixed facts of the messages subpackage: file names, column names, enums and patterns."""

import re
from enum import StrEnum

MESSAGES_SECTION = "messages"

RAW_MESSAGES_FILE_NAME = "raw_messages.parquet"
MESSAGES_FILE_NAME = "messages.parquet"
MANIFEST_FILE_NAME = "messages_manifest.json"
CALIBRATION_FILE_NAME = "translation_calibration.jsonl"
INGEST_REPORT_FILE_NAME = "ingest_report.json"

DISCORD_PLATFORM = "discord"
DISCORD_ID_PREFIX = "discord"
ID_SEPARATOR = ":"

SERVERS_INDEX_FILE_NAME = "servers.json"
SERVER_FILE_SUFFIX = ".json"
XET_DISABLE_VARIABLE = "HF_HUB_DISABLE_XET"
FILE_NAME_PATTERN = r"[A-Za-z0-9_][A-Za-z0-9_.-]*"
SERVER_ID_PATTERN = r"[0-9]{1,32}"
MAX_INDEX_BYTES = 64 * 1024 * 1024
MAX_LOCALE_CHARS = 16
SELECTION_STREAM = "messages.selection"
SERVER_PREFIX_COLUMN = "server_prefix"
TOTAL_COLUMN = "total"
ROWS_COLUMN = "rows"
LINE_COLUMN = "line"
RECORD_COLUMN = "record"
RECORD_END = "}"
TAIL_BYTES = 1 << 20
LOCALE_SEPARATOR = "-"
OPAQUE_ID_HEX_CHARS = 16
DISCORD_TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%S%.f%:z"

UNPINNED_REVISION = "0" * 40

# https://discord.com/developers/docs/resources/message: a message holds at most 4000 characters
MAX_TEXT_CHARS = 4000

MIN_DETECTOR_LANGUAGES = 2
GROUP_SIZE_BUCKET_BOUNDS = (1, 2, 4, 8, 16)
FRACTION_EPSILON = 1e-9

SAMPLING_STREAM = "messages.sampling"
CALIBRATION_STREAM = "messages.calibration"


class IdKind(StrEnum):
    """What an opaque id stands for; it is part of the hashed text, so kinds never collide."""

    SERVER = "server"
    CHANNEL = "channel"


class SourceField(StrEnum):
    """The keys of a Discord Unveiled message object that the adapter reads."""

    ID = "id"
    CHANNEL_ID = "channel_id"
    TIMESTAMP = "timestamp"
    CONTENT = "content"
    IS_BOT = "is_bot"
    MESSAGE_REFERENCE = "message_reference"
    REFERENCED_MESSAGE_ID = "message_id"


class Column(StrEnum):
    """Column names of the raw-message and messages frames."""

    MESSAGE_ID = "message_id"
    SOURCE = "source"
    PLATFORM = "platform"
    CHANNEL_ID = "channel_id"
    PARENT_MESSAGE_ID = "parent_message_id"
    TIMESTAMP = "timestamp"
    TEXT = "text"
    IS_BOT = "is_bot"
    LANGUAGE = "language"
    LANGUAGE_CONFIDENCE = "language_confidence"
    IS_MIXED = "is_mixed"
    STRATUM = "stratum"
    CONTEXT_SOURCE = "context_source"
    DUP_GROUP_ID = "dup_group_id"


class ContextSource(StrEnum):
    """Where a message's context comes from (D16)."""

    REPLY_LINK = "reply_link"
    NONE = "none"


class DropReason(StrEnum):
    """Why language identification dropped a message."""

    TOO_SHORT = "too_short"
    OTHER_LANGUAGE = "other_language"
    LOW_CONFIDENCE = "low_confidence"


class CalibrationOrigin(StrEnum):
    """Which part of the calibration candidate set a pair was drawn into."""

    TOP = "top"
    BAND = "band"


class PairColumn(StrEnum):
    """Columns of the translation candidate pairs and of the calibration export."""

    EN_MESSAGE_ID = "en_message_id"
    ES_MESSAGE_ID = "es_message_id"
    EN_TEXT = "en_text"
    ES_TEXT = "es_text"
    COSINE = "cosine"
    ORIGIN = "origin"
    IS_TRANSLATION = "is_translation"


URL_PATTERN = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
USER_MENTION_PATTERN = re.compile(r"<@!?[0-9a-fA-F]+>")
ROLE_MENTION_PATTERN = re.compile(r"<@&\d+>")
CHANNEL_MENTION_PATTERN = re.compile(r"<#\d+>")
USER_PLACEHOLDER = "<@user>"
ROLE_PLACEHOLDER = "<@role>"
CHANNEL_PLACEHOLDER = "<#channel>"
DISCORD_LINK_PATTERN = re.compile(
    r"(?i)(?:https?://)?(?:(?:ptb|canary)\.)?discord(?:app)?\.com/"
    r"(?:users/[0-9]+|channels/(?:[0-9]+|@me)(?:/[0-9]+){1,2})"
)
DISCORD_LINK_PLACEHOLDER = "<discord-link>"
DISCORD_MEDIA_PATTERN = re.compile(
    r"(?i)(?:https?://)?(?:cdn\.discordapp\.com|media\.discordapp\.net)/[^\s<>)\]]*"
)
DISCORD_MEDIA_PLACEHOLDER = "<discord-media>"
DISCORD_INVITE_PATTERN = re.compile(
    r"(?i)(?:https?://)?(?:discord\.gg|(?:(?:ptb|canary)\.)?discord(?:app)?\.com/invite)"
    r"/[a-z0-9-]+"
)
DISCORD_INVITE_PLACEHOLDER = "<discord-invite>"
MENTION_REPLACEMENTS = (
    (DISCORD_MEDIA_PATTERN, DISCORD_MEDIA_PLACEHOLDER),
    (DISCORD_INVITE_PATTERN, DISCORD_INVITE_PLACEHOLDER),
    (DISCORD_LINK_PATTERN, DISCORD_LINK_PLACEHOLDER),
    (USER_MENTION_PATTERN, USER_PLACEHOLDER),
    (ROLE_MENTION_PATTERN, ROLE_PLACEHOLDER),
    (CHANNEL_MENTION_PATTERN, CHANNEL_PLACEHOLDER),
)
MENTION_PATTERN = re.compile(
    r"<(?:@[!&]?\d+|#\d+)>|<@user>|<@role>|<#channel>|<discord-(?:link|media|invite)>"
    r"|(?<![\w@])@\w+"
)
CUSTOM_EMOJI_PATTERN = re.compile(r"<a?:\w+:\d+>|(?<!\w):[a-z0-9_+-]{2,}:(?!\w)", re.IGNORECASE)
CODE_BLOCK_PATTERN = re.compile(r"```[^`]*(?:`(?!``)[^`]*)*```|`[^`\n]*`")
WHITESPACE_PATTERN = re.compile(r"\s+")
EMOJI_CATEGORY = "So"
EMOJI_SKIN_TONES = range(0x1F3FB, 0x1F400)
EMOJI_JOINERS = frozenset({"\u200d", "\ufe0f", "\ufe0e", "\u20e3"})
