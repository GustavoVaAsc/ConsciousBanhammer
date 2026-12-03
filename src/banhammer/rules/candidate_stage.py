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

        The queue holds the review pairs that have no decision yet, so a reviewer never sees a
        pair twice, whatever the neighbours of a later run. The decision file is only read here,
        never changed: a decision for a pair that is not queued stays in it and applies again
        when the pair is. Canonicalize reads the decisions too, to apply them.

        Raises:
            ReviewFileError: The decision file is unreadable or malformed.
        """
        corpus = self._store.read_corpus()
        pairs = self._generator.generate(corpus)
        self._store.write_candidate_pairs(pairs)
        decided = {(d.rule_a, d.rule_b) for d in self._review.read_entailment_decisions()}
        review = [pair for pair in pairs if pair.outcome is PairOutcome.REVIEW]
        queued = [pair for pair in review if (pair.rule_a, pair.rule_b) not in decided]
        self._review.write_entailment_queue(ReviewQueueBuilder(corpus).entailment_items(queued))
        logger.info(
            "%d candidate pairs, %d queued for review, %d already decided",
            len(pairs),
            len(queued),
            len(review) - len(queued),
        )
        return pairs
