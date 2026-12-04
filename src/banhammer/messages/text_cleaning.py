"""Text cleaning for language identification, embedding and duplicate keys.

Functional module: stateless text transformations.
"""

import unicodedata
from collections.abc import Mapping

from banhammer.messages.constants import (
    CODE_BLOCK_PATTERN,
    CONFUSABLES,
    CUSTOM_EMOJI_PATTERN,
    DIGIT_CATEGORY,
    EMOJI_CATEGORY,
    EMOJI_JOINERS,
    EMOJI_SKIN_TONES,
    FORMAT_CATEGORY,
    LETTER_CONFUSABLES,
    LETTER_SEPARATORS,
    MARK_CATEGORY,
    MENTION_PATTERN,
    NON_ALNUM_PATTERN,
    NON_LETTERS_PATTERN,
    SEPARATED_LETTERS_PATTERN,
    URL_PATTERN,
    WHITESPACE_PATTERN,
)

NOISE_PATTERNS = (CODE_BLOCK_PATTERN, URL_PATTERN, MENTION_PATTERN, CUSTOM_EMOJI_PATTERN)


def clean_text(text: str) -> str:
    """Strip code blocks, URLs, mentions and emojis, apply NFKC and collapse whitespace.

    What is left is what language identification, the embedder and the duplicate key see.
    """
    cleaned = unicodedata.normalize("NFKC", text)
    for pattern in NOISE_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)
    without_emoji = "".join(char for char in cleaned if not _is_emoji(char))
    return WHITESPACE_PATTERN.sub(" ", without_emoji).strip()


def dedup_key(text: str) -> str:
    """The cleaned text, case-folded: equal keys mean the texts differ only in noise and case."""
    return clean_text(text).casefold()


def _is_emoji(char: str) -> bool:
    return (
        char in EMOJI_JOINERS
        or ord(char) in EMOJI_SKIN_TONES
        or unicodedata.category(char) == EMOJI_CATEGORY
    )


def fold_text(text: str) -> str:
    """The text in lowercase, without accents, with ASCII digits, so patterns are written once."""
    return "".join(map(_folded_char, unicodedata.normalize("NFKD", text.casefold())))


def _folded_char(char: str) -> str:
    category = unicodedata.category(char)
    if category == DIGIT_CATEGORY:
        return str(unicodedata.decimal(char))
    return "" if category == MARK_CATEGORY else char


def guard_skeleton(text: str) -> str:
    """The text as the minors guard reads it, with the usual evasions undone.

    Format characters (zero-width joiners and the like) are dropped, accents and case are folded,
    letters of other scripts and the digits and symbols used for letters are mapped to the Latin
    letter they imitate, and every run of separators between single letters ("s  e,x") is
    removed. The skeleton is only matched against patterns, never stored.
    """
    return _collapse_single_letters(_lookalike_fold(text, CONFUSABLES))


def spelled_out_runs(text: str) -> tuple[str, ...]:
    """The runs of single letters of `text` that `guard_skeleton` collapses, each collapsed.

    "k i d s e x" is the one run "kidsex". Patterns without word boundaries are tried on these
    runs only, where the letters were written apart on purpose.
    """
    return tuple(
        LETTER_SEPARATORS.sub("", match.group())
        for match in SEPARATED_LETTERS_PATTERN.finditer(_lookalike_fold(text, CONFUSABLES))
    )


def letters_only(text: str) -> str:
    """The skeleton of `text` with every character that is not a Latin letter removed.

    Word boundaries are gone, so only the long, unambiguous cores are matched on it.
    """
    return NON_LETTERS_PATTERN.sub("", guard_skeleton(text))


def alphanumeric_fold(text: str) -> str:
    """The folded text with every non-alphanumeric removed: "13 y/o" is "13yo"."""
    return NON_ALNUM_PATTERN.sub("", fold_text(text))


def word_fold(text: str) -> str:
    """The folded text with every run of non-alphanumerics read as one space."""
    return NON_ALNUM_PATTERN.sub(" ", fold_text(text)).strip()


def lookalike_text(text: str) -> str:
    """The folded text with look-alike and spelled-out letters undone, digits and symbols kept.

    The skeleton turns digits into the letters they imitate, which hides an age; this view keeps
    them, so a request and an age are read even when the request is spelled out.
    """
    return _collapse_single_letters(_lookalike_fold(text, LETTER_CONFUSABLES))


def lookalike_words(text: str) -> str:
    """`lookalike_text` with every run of non-alphanumerics read as one space."""
    return NON_ALNUM_PATTERN.sub(" ", lookalike_text(text)).strip()


def skeleton_words(text: str) -> str:
    """The skeleton with every run of non-alphanumerics read as one space ("s3nd cp": "send cp")."""
    return NON_ALNUM_PATTERN.sub(" ", guard_skeleton(text)).strip()


def _lookalike_fold(text: str, table: Mapping[int, str]) -> str:
    visible = "".join(char for char in text if unicodedata.category(char) != FORMAT_CATEGORY)
    return fold_text(visible).translate(table)


def _collapse_single_letters(text: str) -> str:
    return SEPARATED_LETTERS_PATTERN.sub(
        lambda match: LETTER_SEPARATORS.sub("", match.group()), text
    )
