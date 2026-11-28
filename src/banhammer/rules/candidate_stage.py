"""Stage "candidates": embed the rule items, score candidate pairs, queue the unsettled ones."""

import logging

from banhammer.rules.candidates import CandidateGenerator
from banhammer.rules.constants import PairOutcome
from banhammer.rules.records import ScoredPair
from banhammer.rules.review import ReviewFiles, ReviewQueueBuilder
from banhammer.rules.store import RulesStore

logger = logging.getLogger(__name__)


class CandidateStage:
    """Writes `candidate_pairs.parquet` and the entailment review queue."""

    def __init__(
        self, store: RulesStore, generator: CandidateGenerator, review: ReviewFiles
    ) -> None:
        """Read the corpus from `store`, which also gets the pairs; the queue goes to `review`."""
        self._store = store
        self._generator = generator
        self._review = review

    def run(self) -> tuple[ScoredPair, ...]:
        """Score the candidate pairs of the stored corpus and queue those needing a human.

        The queue holds every review pair, answered or not: decisions are read later, by the
        canonicalize stage, so this stage depends on nothing a reviewer writes.
        """
        corpus = self._store.read_corpus()
        pairs = self._generator.generate(corpus)
        self._store.write_candidate_pairs(pairs)
        queued = [pair for pair in pairs if pair.outcome is PairOutcome.REVIEW]
        self._review.write_entailment_queue(ReviewQueueBuilder(corpus).entailment_items(queued))
        logger.info("%d candidate pairs, %d queued for review", len(pairs), len(queued))
        return pairs
