"""Reads what the presort works on: the queue, the decisions, the corpus and the candidate pairs."""

from pydantic import BaseModel, ConfigDict

from banhammer.rules import (
    EntailmentDecision,
    EntailmentReviewItem,
    ReviewFiles,
    RuleCorpus,
    RulesStore,
    ScoredPair,
)


class PresortInputs(BaseModel):
    """The four inputs of the presort, read and validated."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    queue: tuple[EntailmentReviewItem, ...]
    decisions: tuple[EntailmentDecision, ...]
    corpus: RuleCorpus
    candidates: tuple[ScoredPair, ...]


class PresortSource:
    """Reads the presort inputs through the stores of `rules`, which validate each file."""

    def __init__(self, store: RulesStore, review: ReviewFiles) -> None:
        """Take the store of the rules artifacts and the review files."""
        self._store = store
        self._review = review

    def read(self) -> PresortInputs:
        """The queue, the decisions, the corpus and the candidate pairs.

        Raises:
            ReviewFileError: The queue is missing, or a review file is malformed.
            SchemaViolationError: A rules artifact is missing or breaks its schema.
        """
        return PresortInputs(
            queue=self._review.read_entailment_queue(),
            decisions=self._review.read_entailment_decisions(),
            corpus=self._store.read_corpus(),
            candidates=self._store.read_candidate_pairs(),
        )
