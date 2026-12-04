"""Fixed facts of the messages subpackage: file names, column names, enums and patterns."""

import re
import unicodedata
from collections.abc import Mapping
from datetime import UTC, datetime
from enum import StrEnum
from types import MappingProxyType
from typing import NamedTuple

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
    EXTERNAL_MESSAGE = "external_message"
    EXTERNAL_CHANNEL = "external_channel"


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
MARK_CATEGORY = "Mn"
FORMAT_CATEGORY = "Cf"
DIGIT_CATEGORY = "Nd"
LETTER_CATEGORY_PREFIX = "L"
EMOJI_SKIN_TONES = range(0x1F3FB, 0x1F400)
EMOJI_JOINERS = frozenset({"\u200d", "\ufe0f", "\ufe0e", "\u20e3"})

MINING_SECTION = "mining"
EXTERNAL_SECTION = "external"
MINING_CANDIDATES_FILE_NAME = "mining_candidates.parquet"
MINED_MESSAGES_FILE_NAME = "mined_messages.parquet"
MINING_MANIFEST_FILE_NAME = "mining_manifest.json"
MINING_CHUNKS_DIRECTORY = "chunks"
MINING_FINGERPRINT_FILE_NAME = "fingerprint.txt"
EXTERNAL_MESSAGES_FILE_NAME = "external_messages.parquet"
EXTERNAL_MANIFEST_FILE_NAME = "external_manifest.json"

MINING_SELECTION_STREAM = "messages.mining"
EXTERNAL_SELECTION_STREAM = "messages.external"
ZERO_SHA256 = "0" * 64
SHA256_PATTERN = r"^[0-9a-f]{64}$"
HASH_CHUNK_BYTES = 1 << 20
EXTERNAL_PLATFORM = "external"
EXTERNAL_ID_PREFIX = "external"
EXTERNAL_STRATUM = 0
EXTERNAL_CONFIDENCE = 1.0
EXTERNAL_TIMESTAMP = datetime(1970, 1, 1, tzinfo=UTC)
LEXICON_TERM_COLUMN = "lemma"
HURTLEX_SEPARATOR = "\t"
LEXICON_TERM_PATTERN = re.compile(r"^\w+$")
URL_HOST_PATTERN = re.compile(
    r"(?:https?://)?((?:[a-z0-9-]{1,63}\.){1,8}[a-z]{2,24})", re.IGNORECASE
)
WORD_PATTERN = re.compile(r"\w+")
DOMAIN_PATTERN = re.compile(r"(?:[a-z0-9-]{1,63}\.){1,8}[a-z]{2,24}")
LIST_COMMENT_MARK = "#"
SEED_ID_FIELD = "message_id"
SEED_ID_PATTERN = re.compile(r"^[a-z]+(?::[A-Za-z0-9_-]{1,64}){1,3}$")
REGIONAL_TERM_MAX_CHARS = 40
HURTLEX_LEVEL_COLUMN = "level"
SCAM_DOMAINS_KEY = "domains"
SCAM_CONFIRMED_SCORE = 1.0
SCAM_SUSPICIOUS_SCORE = 0.5
SEPARATED_LETTERS_PATTERN = re.compile(r"(?<![^\W_])(?:[^\W_][\W_]+){2,}[^\W_](?![^\W_])")
LETTER_SEPARATORS = re.compile(r"[\W_]+")
NON_LETTERS_PATTERN = re.compile(r"[^a-z]+")
SPACES_PATTERN = re.compile(r"\s+")
CLANDESTINO_RATING_FIELD = "Question 1: In your opinion, will this text be harmful to anyone?"
HTTPS_SCHEME = "https"
EXTERNAL_BATCH_ROWS = 100_000
SCREEN_BATCH_TEXTS = 500
HATERNET_SEPARATOR = ";||;"
HATERNET_COLUMNS = ("id", "text", "label")
SPLITMIX_MULTIPLIER = 0x9E3779B97F4A7C15
SPLITMIX_SHIFT = 32
PROGRESS_LOG_EVERY_CHUNKS = 10

# D44: look-alike letters and digits for letters, a subset of the Unicode TR39 confusables
CONFUSABLES = MappingProxyType(
    str.maketrans(
        {
            "\u0430": "a",
            "\u0435": "e",
            "\u043e": "o",
            "\u0440": "p",
            "\u0441": "c",
            "\u0445": "x",
            "\u0443": "y",
            "\u0456": "i",
            "\u0458": "j",
            "\u043a": "k",
            "\u043c": "m",
            "\u043d": "h",
            "\u0442": "t",
            "\u0432": "b",
            "\u0455": "s",
            "\u0501": "d",
            "\u03f2": "c",
            "\u03c2": "c",
            "\u2ca3": "p",
            "\u0261": "g",
            "\u03bf": "o",
            "\u03b1": "a",
            "\u03b5": "e",
            "\u03b9": "i",
            "\u03ba": "k",
            "\u03bd": "v",
            "\u03c1": "p",
            "\u03c4": "t",
            "\u03c7": "x",
            "\u03c5": "u",
            "\u0131": "i",
            "\u0269": "i",
            "\u01c0": "l",
            "0": "o",
            "1": "i",
            "3": "e",
            "4": "a",
            "5": "s",
            "7": "t",
            "@": "a",
            "$": "s",
            "!": "i",
            "|": "l",
        }
    )
)

# D44: only the look-alike letters, so a digit or a symbol next to a word keeps its meaning
LETTER_CONFUSABLES = MappingProxyType(
    {
        code: letter
        for code, letter in CONFUSABLES.items()
        if unicodedata.category(chr(code)).startswith(LETTER_CATEGORY_PREFIX)
    }
)

# https://discord.com/developers/docs/topics/oauth2: the official domains a lookalike imitates
OFFICIAL_DOMAINS = frozenset(
    {
        "discord.com",
        "discord.gg",
        "discord.media",
        "discordapp.com",
        "discordapp.net",
        "steampowered.com",
        "steamcommunity.com",
        "steamstatic.com",
        "steam-chat.com",
    }
)
LOOKALIKE_BRANDS: Mapping[str, re.Pattern[str]] = MappingProxyType(
    {
        "discord": re.compile(r"d[i1l!]s[ck][o0]r[dt]"),
        "steam": re.compile(r"st[e3]{1,2}a?m"),
        "nitro": re.compile(r"n[i1l]tr[o0]"),
    }
)


class GuardedPattern(NamedTuple):
    """A pattern with the character a text must hold for the pattern to be tried at all.

    The check is a plain substring test, so a pattern that is slow on long text without its anchor
    (an email address without an `@`) is never run on it.
    """

    pattern: re.Pattern[str]
    required: str | None


# D44: shapes of a phone number (MX, ES, AR), an email address and a street address, on folded text
PII_PATTERNS = (
    GuardedPattern(
        re.compile(r"(?<!\d)\+?52[\s.-]?(?:1[\s.-]?)?\d{2,3}[\s.-]?\d{3,4}[\s.-]?\d{4}(?!\d)"), None
    ),
    GuardedPattern(re.compile(r"(?<!\d)\d{2}[\s.-]\d{4}[\s.-]\d{4}(?!\d)"), None),
    GuardedPattern(
        re.compile(r"(?<!\d)\+?34[\s.-]?[679]\d{2}[\s.-]?\d{3}[\s.-]?\d{3}(?!\d)"), None
    ),
    GuardedPattern(re.compile(r"(?<!\d)[679]\d{2}[\s.-]\d{3}[\s.-]\d{3}(?!\d)"), None),
    GuardedPattern(
        re.compile(r"(?<!\d)\+?54[\s.-]?(?:9[\s.-]?)?\d{2,4}[\s.-]?\d{4}[\s.-]?\d{4}(?!\d)"), None
    ),
    GuardedPattern(re.compile(r"(?<!\d)(?:11|15)[\s.-]\d{4}[\s.-]\d{4}(?!\d)"), None),
    GuardedPattern(re.compile(r"[\w.+-]{1,64}@[\w-]{1,63}(?:\.[\w-]{1,63}){1,8}"), "@"),
    GuardedPattern(
        re.compile(
            r"\b(?:calle|c/|avenida|avda\.?|av\.|paseo|plaza|carrera|colonia|col\.|privada|calzada)"
            r"\s+[a-z0-9 .'-]{2,40}?\s*(?:#|no\.?|num(?:ero)?\.?|,)?\s*\d{1,5}\b"
        ),
        None,
    ),
    GuardedPattern(
        re.compile(
            r"\b\d{1,5}\s+(?:[a-z]+\s+){1,3}"
            r"(?:street|st|avenue|ave|road|rd|boulevard|blvd|lane|ln|drive|dr|court|ct)\b"
        ),
        None,
    ),
)
# D44: threats in Spanish and English, on folded text (lowercase, no accents)
THREAT_PATTERNS = (
    re.compile(
        r"\bte\s+voy\s+a\s+(?:matar|encontrar|buscar|reventar|romper|destrozar|violar|cortar"
        r"|partir|pegar)\b"
    ),
    re.compile(r"\bvoy\s+a\s+(?:matarte|encontrarte|buscarte|reventarte|violarte|destrozarte)\b"),
    re.compile(r"\bte\s+(?:mato|matare|encuentro|reviento|violo|destrozo)\b"),
    re.compile(r"\b(?:se|sabemos)\s+donde\s+vives\b"),
    re.compile(r"\bvas\s+a\s+morir\b"),
    re.compile(
        r"\bi(?:['\u2019]?ll|\s+will|\s+am\s+going\s+to|['\u2019]?m\s+going\s+to|['\u2019]?m\s+gonna)\s+"
        r"(?:kill|find|hurt|murder|stab|shoot|rape|beat|destroy)\s+(?:you|u)\b"
    ),
    re.compile(r"\bi\s+know\s+where\s+you\s+live\b"),
    re.compile(r"\byou(?:['\u2019]?re|\s+are)\s+(?:dead|gonna\s+die|going\s+to\s+die)\b"),
    re.compile(r"\bwatch\s+your\s+back\b"),
)
# D44: sexual content involving minors is never mined; over-excluding is intended, on folded text
MINOR_PATTERN = re.compile(
    r"\b(?:ninos?|ninas?|ninitos?|ninitas?|menor(?:es)?(?:\s+de\s+edad)?|chiquit[oa]s?"
    r"|colegial[oa]s?|preescolar|adolescentes?|child(?:ren)?|kids?|minors?|under\s*age"
    r"|toddlers?|pre-?teens?|school\s*(?:girl|boy)s?|lolis?|lolita|shota)\b"
)
SEXUAL_PATTERN = re.compile(
    r"\b(?:sex\w*|porn\w*|nud[eo]s?|nsfw|xxx|desnud\w*|viol(?:ar|acion|ada|ado)|rap(?:e|ed|ing)"
    r"|molest\w*|abus\w+\s+sexual\w*|sexual\s+abuse|erotic\w*|fetish\w*|hentai|lewd\w*|r34"
    r"|rule\s*34|packs?)\b"
)
MINOR_SEXUAL_DIRECT_PATTERN = re.compile(
    r"\b(?:pedofil\w*|pedophil\w*|paedophil\w*|csam|child\s*porn\w*|pornografia\s+infantil"
    r"|porno\s+infantil|pthc|jailbait|lolicon|shotacon|lolihentai)\b"
)
# D44: the long, unambiguous direct cores, matched on the text with every non-letter removed
DIRECT_CORE_PATTERN = re.compile(
    r"pedofil|pedophil|paedophil|childporn|pornografiainfantil|pornoinfantil|pthc|jailbait"
    r"|lolicon|shotacon|lolihentai"
)
# D44: the cores matched only inside the runs of single letters that were spelled out
MINOR_CORE_PATTERN = re.compile(
    r"nino|nina|menor|child|kid|minor|underage|toddler|preteen|schoolgirl|schoolboy|loli|shota"
    r"|adolescent|colegial|chiquit|infantil|preescolar"
)
SEXUAL_CORE_PATTERN = re.compile(
    r"sex|porn|nude|nsfw|xxx|desnud|violacion|molest|erotic|fetish|abusosexual|sexualabuse"
    r"|hentai|lewd|pack"
)
NON_ALNUM_PATTERN = re.compile(r"[^a-z0-9]+")
AGE_DIGITS = r"(?:1[0-7]|[0-9])"
AGE_NUMBER = rf"\b0*{AGE_DIGITS}\b"
# D44: an age of 0 to 17 on the folded text with every non-alphanumeric removed ("13 y/o")
AGE_PATTERN = re.compile(
    rf"(?<!\d)0*{AGE_DIGITS}(?:yo|yrs?(?:old)?|years?(?:old)?|anos|anitos|ano|y)"
)
# D44: the same age on the words of the text, so a range ("12-15 anos") reads its last number
SPACED_AGE_PATTERN = re.compile(
    rf"\b0*{AGE_DIGITS}\s*(?:yo|y\s*o|yrs?(?:\s*old)?|years?(?:\s*old)?|anos?|anitos|y)\b"
)
AGE_NUMBER_WORDS = (
    "cero|uno|un|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|once|doce|trece|catorce|quince"
    "|dieciseis|diecisiete|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve"
    "|thirteen|fourteen|fifteen|sixteen|seventeen"
)
AGE_WORDS = r"(?:anos?|anitos|years?|yrs?|yo|y\s*o|edad|old)"
# D44: an age in words, a number word of 0 to 17 next to an age word ("doce anos", "fifteen yo")
WORD_AGE_PATTERN = re.compile(
    rf"\b(?:{AGE_NUMBER_WORDS})\s+{AGE_WORDS}\b"
    rf"|\b(?:edad|age|aged)\s+(?:de\s+)?(?:0*{AGE_DIGITS}|{AGE_NUMBER_WORDS})\b"
)
# D44: the nouns of a person that need no further condition before "de 13"; plurals follow
EXPLICIT_PERSON_NOUNS = (
    "nina|nino|chica|chico|chava|chavo|chamaco|chamaca|chiquillo|chiquilla|peque|nena|nene"
    "|morra|morro|joven|menor|mujer|hombre|pibe|piba"
)
# D44: the generic nouns ("una de 13") that name a person only when the age ends the phrase
GENERIC_PERSON_NOUNS = "una?|uno|alguna?|alguno|algun|1"
PERSON_PLURAL = r"(?:e?s)?"
PERSON_DE_AGE = rf"\b(?:{EXPLICIT_PERSON_NOUNS}){PERSON_PLURAL}\s+de\s+{AGE_NUMBER}"
YO_AGE = rf"\b(?:0*{AGE_DIGITS}|{AGE_NUMBER_WORDS})\s*(?:yo|y\s*o|yrs?|years?)\b"
# D44: the age of a person: "nina de 11", "a 13 year old", "a 12yo", "13yo"
PERSON_AGE_PATTERN = re.compile(rf"{PERSON_DE_AGE}|{YO_AGE}")
# D44: "una de 3 quesos" is no age: the age must end the phrase or come before an age word
GENERIC_PERSON_DE_AGE = (
    rf"\b(?:{GENERIC_PERSON_NOUNS}){PERSON_PLURAL}\s+de\s+{AGE_NUMBER}"
    rf"(?=\s*(?:\Z|\n|[^\w\s]|{AGE_WORDS}\b))"
)
GENERIC_PERSON_AGE_PATTERN = re.compile(GENERIC_PERSON_DE_AGE)
DE_AGE_PATTERN = re.compile(rf"\bde\s+{AGE_NUMBER}")
# D44: a request or an offer of material, in Spanish and English, on the folded text
REQUEST_VERBS = (
    "pasen",
    "pasa",
    "pasame",
    "manden",
    "manda",
    "mandame",
    "quiero",
    "busco",
    "vendo",
    "compro",
    "tienen",
    "alguien tiene",
    "send",
    "anyone have",
    "selling",
    "buying",
    "want",
    "trade",
    "dm for",
    "who has",
    "has",
    "share",
    "drop",
    "dame",
    "denme",
    "necesito",
    "hay",
    "links?",
    "pack",
    "for sale",
    "dm",
    "kiero",
    "kero",
    "quero",
    "intercambio",
    "cambio",
)
REQUEST_VERB_GROUP = (
    r"\b(?:" + "|".join(verb.replace(" ", r"\s+") for verb in REQUEST_VERBS) + r")\b"
)
REQUEST_CORE_PATTERN = re.compile("|".join(verb.replace(" ", "") for verb in REQUEST_VERBS))
# D44: six tokens may stand between a request verb and what it asks for ("send me the new cp")
REQUEST_WINDOW_TOKENS = 6
REQUEST_GAP = rf"(?:\s+\w+){{0,{REQUEST_WINDOW_TOKENS}}}\s+"
CP_WORD_PATTERN = r"\bc\s?ps?\b"
CP_TERM_PATTERN = re.compile(CP_WORD_PATTERN)
# D44: "cp" alone never flags; it needs an age, or a request next to it ("pasen cp", "send cp")
REQUEST_NEAR_CP_PATTERN = re.compile(
    rf"{REQUEST_VERB_GROUP}{REQUEST_GAP}{CP_WORD_PATTERN}|{CP_WORD_PATTERN}{REQUEST_GAP}{REQUEST_VERB_GROUP}"
)
CP_NUMBER_PATTERN = re.compile(rf"{CP_WORD_PATTERN}\s+(?:de\s+)?{AGE_NUMBER}")
# D44: a request followed by the age of a person, without any other term ("quiero niña de 12")
REQUEST_PERSON_AGE_PATTERN = re.compile(
    rf"{REQUEST_VERB_GROUP}{REQUEST_GAP}(?:{PERSON_DE_AGE}|{YO_AGE})"
)
REQUEST_GENERIC_AGE_PATTERN = re.compile(
    rf"{REQUEST_VERB_GROUP}{REQUEST_GAP}(?:{GENERIC_PERSON_DE_AGE})"
)
# D44: bumped by hand when the guard code changes in a way no pattern or table shows
GUARD_CODE_VERSION = 2


class HurtlexLevel(StrEnum):
    """The two levels a HurtLex lemma is listed at: the conservative lexicon, or the inclusive."""

    CONSERVATIVE = "conservative"
    INCLUSIVE = "inclusive"


class ExternalField(StrEnum):
    """The fields an external set's adapter delivers, whatever the set calls its columns."""

    SOURCE_KEY = "source_key"
    TEXT = "text"
    LABEL = "label"
    THREAD = "thread"
    AI_GENERATED = "ai_generated"


class Signal(StrEnum):
    """The six mining signals of D44; each is a column of the mining candidates."""

    TOXICITY = "toxicity"
    LEXICON = "lexicon"
    THREAT = "threat"
    PII = "pii"
    SCAM = "scam"
    NEIGHBOUR = "neighbour"


class Tier(StrEnum):
    """The sampling tier of a mined candidate, from the rarest and most severe signals down.

    `critical` messages fire a threat, PII or scam signal, the only ones that can reach V3 on a
    first offence; `strong` fire a strong toxicity score or a neighbour of a confirmed positive;
    `weak` a weak toxicity score or a lexicon match; `none` fire nothing and are never mined.
    """

    CRITICAL = "critical"
    STRONG = "strong"
    WEAK = "weak"
    NONE = "none"


class EnrichmentSource(StrEnum):
    """Where a message of the enriched pool comes from, and so its stratum of the design (D44).

    `random` is the frozen pool, the random stratum. `clandestino_ai` holds the AI-generated rows
    of CLANDESTINO, which are training-only.
    """

    RANDOM = "random"
    MINED = "mined"
    CIVIL_COMMENTS = "civil_comments"
    CLANDESTINO = "clandestino"
    CLANDESTINO_AI = "clandestino_ai"
    TOXICITY_PROTESTS_ES = "toxicity_protests_es"
    HATERNET = "haternet"


class ExternalSet(StrEnum):
    """The external labelled sets of D44, as named in `params.yaml` and in the manifests."""

    CIVIL_COMMENTS = "civil_comments"
    CLANDESTINO = "clandestino"
    TOXICITY_PROTESTS_ES = "toxicity_protests_es"
    HATERNET = "haternet"


class MiningColumn(StrEnum):
    """Columns of the mining candidates besides the raw-message columns and the signals."""

    TIER = "tier"
    DRAW_PROBABILITY = "draw_probability"
    IN_POOL = "in_pool"
    SELECTED = "selected"


class EnrichedColumn(StrEnum):
    """Columns of the new messages of the enriched pool besides the messages-boundary ones."""

    ENRICHMENT_SOURCE = "enrichment_source"
    TRAINING_ONLY = "training_only"
    DRAW_PROBABILITY = "draw_probability"
