"""The keyword matcher: Aho-Corasick over normalized text with an offset map back (D10)."""

import unicodedata
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import groupby
from operator import itemgetter

import ahocorasick
from pydantic import Field

from banhammer.models.constants import (
    COMBINING_MARK_CATEGORY,
    CONTEXTUAL_LEET_MAP,
    KEPT_LETTER,
    LEET_MAP,
    MARK_CATEGORY_PREFIX,
    UNICODE_COMPATIBILITY_FORM,
    UNICODE_DECOMPOSED_FORM,
    WORD_CHARACTER_CATEGORIES,
    ZERO_WIDTH_CHARACTERS,
)
from banhammer.models.errors import InvalidKeywordError
from banhammer.models.records import ModelsRecord
from banhammer.models.settings import KeywordSettings

Entry = tuple[str, int, int]


@dataclass(frozen=True)
class NormalizedText:
    """Normalized text and, for each of its characters, the span `(start, end)` it came from.

    The span is a half-open range of the original text: a folded run of equal characters or a
    letter with its combining accent covers more than one original character.
    """

    text: str
    spans: tuple[tuple[int, int], ...]


class KeywordHit(ModelsRecord):
    """One keyword found in a text, as the half-open range `[start, end)` of the original text."""

    keyword: str
    start: int = Field(ge=0)
    end: int = Field(gt=0)


class TextNormalizer:
    """Folds forms, case, accents, leetspeak and repeats, keeping where each character came from.

    The text is cut into clusters (a character and the combining marks after it). Each cluster is
    put in NFKC, which composes `n` and a combining tilde into `ñ` and turns fullwidth letters into
    plain ones, and then casefolded. Accents are stripped except on `ñ`, since `ano` and `año` are
    different words; zero-width characters are dropped; the digits of `LEET_MAP` become the
    letters they stand for, and `@` and `$` do so only between letters or digits, so a mention
    such as `@puta` keeps its `@`; a run of `repeat_fold_min` or more equal characters becomes
    one (`hdpppp` becomes `hdp`). Every output character keeps the span of the original
    cluster it came from. The same folding is applied to the keywords, so both sides agree.
    """

    def __init__(self, settings: KeywordSettings) -> None:
        """Take the run length from which equal characters fold."""
        self._repeat_fold_min = settings.repeat_fold_min

    def normalize(self, text: str) -> NormalizedText:
        """The normalized form of `text` with its offset map."""
        entries: list[Entry] = []
        for start, end, cluster in _clusters(text):
            folded = self._fold_cluster(cluster)
            if folded:
                entries.extend((piece, start, end) for piece in folded)
            elif entries:
                character, first, _ = entries[-1]
                entries[-1] = (character, first, end)
        folded_runs = [
            run
            for _, group in groupby(_contextual_leet(entries), key=itemgetter(0))
            for run in self._fold_run(list(group))
        ]
        return NormalizedText(
            text="".join(character for character, _, _ in folded_runs),
            spans=tuple((start, end) for _, start, end in folded_runs),
        )

    def _fold_run(self, run: list[Entry]) -> list[Entry]:
        if len(run) < self._repeat_fold_min:
            return run
        character, start, _ = run[0]
        return [(character, start, run[-1][2])]

    @staticmethod
    def _fold_cluster(cluster: str) -> str:
        composed = unicodedata.normalize(UNICODE_COMPATIBILITY_FORM, cluster).casefold()
        pieces = (
            piece
            for character in composed
            for piece in (
                character
                if character == KEPT_LETTER
                else unicodedata.normalize(UNICODE_DECOMPOSED_FORM, character)
            )
            if unicodedata.category(piece) != COMBINING_MARK_CATEGORY
            and piece not in ZERO_WIDTH_CHARACTERS
        )
        return "".join(LEET_MAP.get(piece, piece) for piece in pieces)


def _clusters(text: str) -> Iterator[tuple[int, int, str]]:
    start = 0
    for index in range(1, len(text) + 1):
        if index == len(text) or not unicodedata.category(text[index]).startswith(
            MARK_CATEGORY_PREFIX
        ):
            yield start, index, text[start:index]
            start = index


def _contextual_leet(entries: list[Entry]) -> list[Entry]:
    kinds = [character in CONTEXTUAL_LEET_MAP for character, _, _ in entries]
    result: list[Entry] = []
    position = 0
    for is_symbol, run in groupby(kinds):
        end = position + len(list(run))
        block = entries[position:end]
        before = entries[position - 1][0] if position > 0 else ""
        after = entries[end][0] if end < len(entries) else ""
        if is_symbol and _is_word_character(before) and _is_word_character(after):
            block = [(CONTEXTUAL_LEET_MAP[character], s, e) for character, s, e in block]
        result.extend(block)
        position = end
    return result


class KeywordMatcher:
    """Finds a fixed set of keywords in texts, whatever their case, accents or leetspeak.

    The keywords go through the same `TextNormalizer` as the text and into one `pyahocorasick`
    automaton, so one pass finds every keyword, overlapping ones included. Hits are reported on
    the original text, so highlight markers can be inserted there (doc 4.5). With `whole_word`, a
    hit must not touch a letter or digit on either side, so `puta` is not found in
    `computadora`.
    """

    def __init__(
        self, keywords: Sequence[str], normalizer: TextNormalizer, *, whole_word: bool
    ) -> None:
        """Build the automaton.

        Raises:
            InvalidKeywordError: There are no keywords, or one is blank once normalized.
        """
        if not keywords:
            message = "a keyword matcher needs at least one keyword"
            raise InvalidKeywordError(message)
        self._normalizer = normalizer
        self._whole_word = whole_word
        given: dict[str, list[str]] = {}
        for keyword in dict.fromkeys(keywords):
            folded = normalizer.normalize(keyword).text
            if not folded.strip():
                message = f"keyword {keyword!r} is blank once normalized"
                raise InvalidKeywordError(message)
            given.setdefault(folded, []).append(keyword)
        self._automaton = ahocorasick.Automaton()
        for folded, keywords_given in given.items():
            self._automaton.add_word(folded, (folded, tuple(keywords_given)))
        self._automaton.make_automaton()

    def find(self, text: str) -> tuple[KeywordHit, ...]:
        """The keywords in `text`, ordered by position, with offsets into `text` itself."""
        normalized = self._normalizer.normalize(text)
        hits = [
            KeywordHit(
                keyword=keyword,
                start=normalized.spans[last - len(folded) + 1][0],
                end=normalized.spans[last][1],
            )
            for last, (folded, keywords_given) in self._automaton.iter(normalized.text)
            if self._is_whole_word(normalized.text, last - len(folded) + 1, last + 1)
            for keyword in keywords_given
        ]
        return tuple(sorted(hits, key=lambda hit: (hit.start, hit.end, hit.keyword)))

    def _is_whole_word(self, text: str, start: int, end: int) -> bool:
        if not self._whole_word:
            return True
        before = text[start - 1] if start > 0 else ""
        after = text[end] if end < len(text) else ""
        return not (_is_word_character(before) or _is_word_character(after))


def _is_word_character(character: str) -> bool:
    return bool(character) and unicodedata.category(character)[0] in WORD_CHARACTER_CATEGORIES
