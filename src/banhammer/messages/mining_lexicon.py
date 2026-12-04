"""The lexicon that chooses candidates: HurtLex ES and EN plus the owner's regional list (D44).

HurtLex is CC BY-NC-SA 4.0. It only chooses which messages a human labels; the terms are held in
memory for one run and are never written to an artifact, a log or the repository. Which levels
of HurtLex are used is a setting (`hurtlex_levels`): the conservative level only keeps the weak
tier to terms that are offensive on their own.
"""

import logging
from pathlib import Path

import polars as pl

from banhammer.messages.checksum import require_checksum
from banhammer.messages.constants import (
    HURTLEX_LEVEL_COLUMN,
    HURTLEX_SEPARATOR,
    LEXICON_TERM_COLUMN,
    LEXICON_TERM_PATTERN,
    REGIONAL_TERM_MAX_CHARS,
)
from banhammer.messages.errors import MiningError
from banhammer.messages.mining_settings import LexiconSettings, PinnedFile
from banhammer.messages.text_cleaning import fold_text

logger = logging.getLogger(__name__)


class LexiconLoader:
    """Reads the lexicon files named in the settings into one set of folded single words."""

    def __init__(self, settings: LexiconSettings) -> None:
        """Read the files of `settings`; HurtLex files are checked against their pinned sha256."""
        self._settings = settings

    def load(self) -> frozenset[str]:
        """The folded single-word terms of all three files; a term of several words is skipped.

        Raises:
            MiningError: A HurtLex file is missing, differs from its pin, cannot be read or lacks
                a column, or the regional file is missing or holds a line that is not one term;
                the message gives line numbers, never text.
        """
        terms = {
            *self._hurtlex(self._settings.hurtlex_es),
            *self._hurtlex(self._settings.hurtlex_en),
            *self._regional(self._settings.regional_file),
        }
        words = frozenset(term for term in terms if LEXICON_TERM_PATTERN.match(term))
        logger.info("lexicon: %d single-word terms, %d skipped", len(words), len(terms - words))
        return words

    def _hurtlex(self, pinned: PinnedFile) -> set[str]:
        require_checksum(pinned.path, pinned.sha256)
        try:
            table = pl.read_csv(
                pinned.path, separator=HURTLEX_SEPARATOR, infer_schema=False, quote_char=None
            )
        except pl.exceptions.PolarsError as error:
            message = f"{pinned.path}: the HurtLex file cannot be read ({type(error).__name__})"
            raise MiningError(message) from None
        missing = {LEXICON_TERM_COLUMN, HURTLEX_LEVEL_COLUMN} - set(table.columns)
        if missing:
            message = f"{pinned.path}: a HurtLex file needs the columns {sorted(missing)}"
            raise MiningError(message)
        levels = [level.value for level in self._settings.hurtlex_levels]
        chosen = table.filter(pl.col(HURTLEX_LEVEL_COLUMN).is_in(levels))
        return {fold_text(term) for term in chosen[LEXICON_TERM_COLUMN].drop_nulls()}

    def _regional(self, path: Path) -> set[str]:
        if not path.is_file():
            message = f"{path}: the owner's regional lexicon file is missing"
            raise MiningError(message)
        lines = path.read_text(encoding="utf-8").splitlines()
        stripped = [(number, line.strip()) for number, line in enumerate(lines, start=1)]
        terms = [(number, line) for number, line in stripped if line]
        bad = [number for number, line in terms if not _is_term(line)]
        if bad:
            message = (
                f"{path}: lines {bad} are not one word of at most "
                f"{REGIONAL_TERM_MAX_CHARS} characters"
            )
            raise MiningError(message)
        return {fold_text(line) for _, line in terms}


def _is_term(line: str) -> bool:
    return len(line) <= REGIONAL_TERM_MAX_CHARS and LEXICON_TERM_PATTERN.fullmatch(line) is not None
