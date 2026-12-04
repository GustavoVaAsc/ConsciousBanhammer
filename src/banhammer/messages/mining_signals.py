"""The six mining signals of D44, each a class that scores a batch of texts between 0 and 1.

The two that need a model take it as an injected object (`ToxicityScorer`, `Embedder`), so the
tests run on doubles. The others are patterns over folded text, so a pattern is written once, in
lowercase and without accents. A batch is folded once (`TextBatch`), not once by each signal.
`MinorSexualGuard` is not a signal: it finds the messages the pool never seeks out, which the
miner drops and only counts.
"""

from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Protocol, Self

import numpy as np
from numpy.typing import NDArray

from banhammer.embeddings import Embedder, ExactNeighbourSearch
from banhammer.messages.constants import (
    LOOKALIKE_BRANDS,
    OFFICIAL_DOMAINS,
    PII_PATTERNS,
    SCAM_CONFIRMED_SCORE,
    SCAM_SUSPICIOUS_SCORE,
    THREAT_PATTERNS,
    URL_HOST_PATTERN,
    WORD_PATTERN,
    GuardedPattern,
    Signal,
)
from banhammer.messages.guard_text import GuardText
from banhammer.messages.text_cleaning import fold_text
from banhammer.messages.toxicity_scorer import ToxicityScorer

HIT = 1.0
MISS = 0.0
DOT = "."


@dataclass(frozen=True)
class TextBatch:
    """The texts of a chunk as written, and folded the first time a signal asks for them.

    Each text is folded once for every signal, and not at all when only the signals that read
    the text as written (the models) see the batch.
    """

    raw: tuple[str, ...]

    @classmethod
    def of(cls, texts: Iterable[str]) -> Self:
        """A batch of `texts`."""
        return cls(tuple(texts))

    @cached_property
    def folded(self) -> tuple[str, ...]:
        """`raw` folded by `fold_text`, in the same order."""
        return tuple(fold_text(text) for text in self.raw)


class MiningSignal(Protocol):
    """A mining signal: the column it fills and its score for each text of a batch."""

    @property
    def name(self) -> Signal:
        """The signal, which names its column in the candidates."""
        ...

    def score(self, batch: TextBatch) -> NDArray[np.float32]:
        """One score in [0, 1] per text, in the order of the batch; 0 when the signal is silent."""
        ...


def _hits(flags: Sequence[bool]) -> NDArray[np.float32]:
    return np.where(np.asarray(flags, dtype=bool), HIT, MISS).astype(np.float32)


class ToxicitySignal:
    """The probability of a toxicity classifier (insults, harassment, hate)."""

    name = Signal.TOXICITY

    def __init__(self, scorer: ToxicityScorer) -> None:
        """Score with `scorer`, a model or a test double."""
        self._scorer = scorer

    def score(self, batch: TextBatch) -> NDArray[np.float32]:
        """The toxic probability of each text, read from the text as written."""
        return self._scorer.score(batch.raw)


class LexiconSignal:
    """1 when a message holds a word of the lexicon (HurtLex and the regional list), else 0."""

    name = Signal.LEXICON

    def __init__(self, terms: Collection[str]) -> None:
        """Match the folded single words in `terms`."""
        self._terms = frozenset(terms)

    def score(self, batch: TextBatch) -> NDArray[np.float32]:
        """1 for the texts with a lexicon word, 0 for the others."""
        return _hits(
            [not self._terms.isdisjoint(WORD_PATTERN.findall(text)) for text in batch.folded]
        )


class PatternSignal:
    """1 when a message matches one of a set of patterns written for folded text, else 0.

    Used for the threat patterns and the PII shapes (phone numbers, emails and street addresses).
    A pattern with a required character is tried only on texts that hold it.
    """

    def __init__(self, name: Signal, patterns: Sequence[GuardedPattern]) -> None:
        """Score the signal `name` by the patterns in `patterns`."""
        self._name = name
        self._patterns = tuple(patterns)

    @classmethod
    def threats(cls) -> Self:
        """The signal of the Spanish and English threat patterns."""
        return cls(Signal.THREAT, [GuardedPattern(p, None) for p in THREAT_PATTERNS])

    @classmethod
    def personal_data(cls) -> Self:
        """The signal of the phone, email and address shapes."""
        return cls(Signal.PII, PII_PATTERNS)

    @property
    def name(self) -> Signal:
        """The signal this instance fills."""
        return self._name

    def score(self, batch: TextBatch) -> NDArray[np.float32]:
        """1 for the texts that match a pattern, 0 for the others."""
        return _hits([self._matches(text) for text in batch.folded])

    def _matches(self, text: str) -> bool:
        return any(
            (guarded.required is None or guarded.required in text) and guarded.pattern.search(text)
            for guarded in self._patterns
        )


class ScamSignal:
    """The scam score of a message: 1 for a confirmed scam domain or a lookalike, less for a doubt.

    A link to a domain of the scam list or to a lookalike of discord, steam or nitro scores 1; a
    link to a domain of the list of suspicious ones scores `SCAM_SUSPICIOUS_SCORE`, which puts the
    message in the weak tier and not the critical one.
    """

    name = Signal.SCAM

    def __init__(self, domains: Collection[str], suspicious: Collection[str] = ()) -> None:
        """Match links to `domains` and `suspicious` and to their subdomains."""
        self._domains = frozenset(domains)
        self._suspicious = frozenset(suspicious)

    def score(self, batch: TextBatch) -> NDArray[np.float32]:
        """The score of each text: 1, the suspicious score or 0."""
        return np.asarray([self._score_one(text) for text in batch.folded], dtype=np.float32)

    def _score_one(self, folded: str) -> float:
        if DOT not in folded:
            return MISS
        hosts = [match.group(1) for match in URL_HOST_PATTERN.finditer(folded)]
        if any(self._is_listed(host, self._domains) or _is_lookalike(host) for host in hosts):
            return SCAM_CONFIRMED_SCORE
        if any(self._is_listed(host, self._suspicious) for host in hosts):
            return SCAM_SUSPICIOUS_SCORE
        return MISS

    @staticmethod
    def _is_listed(host: str, domains: frozenset[str]) -> bool:
        return any(parent in domains for parent in _parents(host))


class NeighbourSignal:
    """The cosine of a message to the nearest owner-confirmed positive, in LaBSE space."""

    name = Signal.NEIGHBOUR

    def __init__(
        self, embedder: Embedder, seeds: NDArray[np.float32], search: ExactNeighbourSearch
    ) -> None:
        """Compare with `seeds`, the embeddings of the confirmed positives; no seeds, no signal."""
        self._embedder = embedder
        self._seeds = seeds
        self._search = search

    def score(self, batch: TextBatch) -> NDArray[np.float32]:
        """The best cosine of each text to a seed, 0 for a text with no seed in range."""
        scores = np.zeros(len(batch.raw), dtype=np.float32)
        if len(batch.raw) == 0 or len(self._seeds) == 0:
            return scores
        pairs = self._search.between(self._embedder.encode(list(batch.raw)), self._seeds)
        np.maximum.at(scores, pairs.query_indices, pairs.scores)
        return scores


class MinorSexualGuard:
    """Finds the messages that join sexual content and minors, which are never mined (D44).

    A best-effort word-pattern filter that over-flags on purpose: a flagged message is dropped,
    counted and never written out. Its limits are new slang, content that is only implied and
    images; the judge reads every pair and the labelling app lets the annotator skip an item.

    A message is flagged when it names child sexual abuse directly, or holds both a sexual term
    and a term for a minor (`GuardText` lists the views: invisible characters, look-alike
    letters, digits for letters and spaced-out letters are undone). An age is a minor term in
    digits, in words, or as the age of a person. Two things flag without a sexual term. `cp`
    (child porn) is also an everyday word, so it flags only with an age in the message or a
    request verb within a few tokens ("pasen cp"). And a request verb followed by the age of a
    person ("quiero una de 13") flags. An age alone never does.
    """

    def flags(self, texts: Sequence[str]) -> NDArray[np.bool_]:
        """True for each text the pool must not seek out."""
        return np.asarray([self._flagged(GuardText(text)) for text in texts], dtype=bool)

    @staticmethod
    def _flagged(text: GuardText) -> bool:
        return (
            text.names_abuse_directly()
            or (text.has_minor_term() and text.has_sexual_term())
            or text.requests_cp()
            or text.requests_person_age()
            or (text.has_cp() and (text.has_age() or text.has_cp_followed_by_number()))
        )


def _parents(host: str) -> list[str]:
    labels = host.split(".")
    return [".".join(labels[start:]) for start in range(len(labels) - 1)]


def _is_lookalike(host: str) -> bool:
    official = any(parent in OFFICIAL_DOMAINS for parent in _parents(host))
    return not official and any(brand.search(host) for brand in LOOKALIKE_BRANDS.values())
