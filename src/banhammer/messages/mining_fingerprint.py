"""The fingerprint of what decides the scores of a mining chunk, for the checkpoints (D44).

Functional module: one stateless hash of settings and input files.
"""

import hashlib
import json

from banhammer.messages.checksum import sha256_of
from banhammer.messages.constants import (
    AGE_PATTERN,
    CONFUSABLES,
    CP_NUMBER_PATTERN,
    CP_TERM_PATTERN,
    DE_AGE_PATTERN,
    DIGIT_CATEGORY,
    DIRECT_CORE_PATTERN,
    FORMAT_CATEGORY,
    GENERIC_PERSON_AGE_PATTERN,
    GUARD_CODE_VERSION,
    LETTER_CATEGORY_PREFIX,
    LETTER_CONFUSABLES,
    LETTER_SEPARATORS,
    MARK_CATEGORY,
    MINOR_CORE_PATTERN,
    MINOR_PATTERN,
    MINOR_SEXUAL_DIRECT_PATTERN,
    NON_ALNUM_PATTERN,
    NON_LETTERS_PATTERN,
    PERSON_AGE_PATTERN,
    PII_PATTERNS,
    REQUEST_CORE_PATTERN,
    REQUEST_GENERIC_AGE_PATTERN,
    REQUEST_NEAR_CP_PATTERN,
    REQUEST_PERSON_AGE_PATTERN,
    REQUEST_WINDOW_TOKENS,
    SEPARATED_LETTERS_PATTERN,
    SEXUAL_CORE_PATTERN,
    SEXUAL_PATTERN,
    SPACED_AGE_PATTERN,
    SPACES_PATTERN,
    THREAT_PATTERNS,
    WORD_AGE_PATTERN,
)
from banhammer.messages.mining_settings import MiningSettings
from banhammer.messages.settings import LanguageSettings


def guard_version() -> str:
    """A sha256 over the patterns and tables that decide what the guards and patterns flag."""
    parts = {
        "guard": [
            pattern.pattern
            for pattern in (
                MINOR_PATTERN,
                SEXUAL_PATTERN,
                MINOR_SEXUAL_DIRECT_PATTERN,
                SEPARATED_LETTERS_PATTERN,
                LETTER_SEPARATORS,
                NON_LETTERS_PATTERN,
                NON_ALNUM_PATTERN,
                SPACES_PATTERN,
                DIRECT_CORE_PATTERN,
                MINOR_CORE_PATTERN,
                SEXUAL_CORE_PATTERN,
                AGE_PATTERN,
                SPACED_AGE_PATTERN,
                WORD_AGE_PATTERN,
                PERSON_AGE_PATTERN,
                GENERIC_PERSON_AGE_PATTERN,
                DE_AGE_PATTERN,
                CP_TERM_PATTERN,
                CP_NUMBER_PATTERN,
                REQUEST_CORE_PATTERN,
                REQUEST_NEAR_CP_PATTERN,
                REQUEST_PERSON_AGE_PATTERN,
                REQUEST_GENERIC_AGE_PATTERN,
            )
        ],
        "confusables": sorted(CONFUSABLES.items()),
        "letter_confusables": sorted(LETTER_CONFUSABLES.items()),
        "threats": [pattern.pattern for pattern in THREAT_PATTERNS],
        "pii": [(guarded.pattern.pattern, guarded.required) for guarded in PII_PATTERNS],
        "categories": [FORMAT_CATEGORY, MARK_CATEGORY, DIGIT_CATEGORY, LETTER_CATEGORY_PREFIX],
        "request_window": REQUEST_WINDOW_TOKENS,
        "code": GUARD_CODE_VERSION,
    }
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def mining_run_fingerprint(
    settings: MiningSettings,
    language: LanguageSettings,
    strata: int,
    embedder_revision: str,
    inputs: str,
) -> str:
    """A sha256 over the model, the inputs, the thresholds and the sizes that decide a chunk.

    `inputs` identifies the messages read (`MessageStore.input_identity`).

    The quotas are left out: they decide the draw, which runs on the checkpoints, not the scores.
    """
    tiers = settings.tiers
    parts = [
        settings.toxicity.model_dump_json(),
        language.model_dump_json(),
        embedder_revision,
        inputs,
        str(strata),
        str(settings.chunk_rows),
        str(settings.neighbours.k),
        f"{tiers.toxicity_strong}:{tiers.toxicity_weak}:{tiers.neighbour_min_cosine}",
        ",".join(level.value for level in settings.lexicon.hurtlex_levels),
        settings.lexicon.hurtlex_es.sha256,
        settings.lexicon.hurtlex_en.sha256,
        settings.scam.confirmed.sha256,
        settings.scam.suspicious.sha256,
        sha256_of(settings.lexicon.regional_file),
        sha256_of(settings.neighbours.seeds_file),
        guard_version(),
    ]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()
