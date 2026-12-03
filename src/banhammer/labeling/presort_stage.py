"""Stage "presort": sort the entailment review queue by the judge's P(same) and validate it."""

import logging
from collections.abc import Sequence

from banhammer.labeling.constants import (
    COSINE_BASELINE,
    NLI_BASELINE,
    RULE_PAIR_PROMPT_VERSION,
)
from banhammer.labeling.errors import (
    JudgeAttemptsExhaustedError,
    JudgeRejectedError,
    UnscoredShareError,
    VerdictLogprobError,
)
from banhammer.labeling.presort_item import PresortedItem
from banhammer.labeling.presort_metrics import PresortMetrics, PresortProvenance
from banhammer.labeling.presort_source import PresortInputs, PresortSource
from banhammer.labeling.presort_store import PresortStore
from banhammer.labeling.presort_validator import PresortValidator, ScoredDecision
from banhammer.labeling.rule_pair_scorer import PairJudgement, RulePairScorer
from banhammer.rules import EntailmentReviewItem, ReviewDecisionChecker

logger = logging.getLogger(__name__)

NEVER_REMOVED = 1.0


class UnscoredLimit:
    """Counts the pairs the judge could not answer and stops the run above a share of all pairs.

    The share is of every pair the stage will ask about, so it can only grow: once it is above the
    limit the finished run would be too, and stopping now spares the rest of the calls.
    """

    def __init__(self, total: int, max_share: float) -> None:
        """Take the number of pairs to ask about and the largest share that may go unanswered."""
        self._total = total
        self._max_share = max_share
        self._count = 0

    def record(self) -> None:
        """Count one more unscored pair.

        Raises:
            UnscoredShareError: The unanswered pairs are above the share.
        """
        self._count += 1
        if self._count / self._total > self._max_share:
            message = (
                f"{self._count} of {self._total} pairs were left unscored, above "
                f"presort.max_unscored_share {self._max_share:g}: the judge, the prompt or the "
                "rule texts are wrong. Nothing was written, and the answers already stored stay "
                "in the cache"
            )
            raise UnscoredShareError(message)

    @property
    def count(self) -> int:
        """The pairs left unanswered so far."""
        return self._count


class PresortStage:
    """Asks the judge about every queued pair, sorts the queue and validates the score.

    The sorted queue holds exactly the pairs of the queue, each with the judge's answers
    (`PresortedItem`), the likeliest matches first. The stage ranks and annotates only: it
    writes no decision and drops no pair, and the score never accepts or rejects one. It also
    asks the judge about the pairs the reviewer has already decided, to measure how the score
    would have ordered them (`PresortValidator`).

    A pair the judge refuses (for instance one too long for its context), or whose answer has no
    usable logprobs or a label its token does not start (`VerdictLogprobError`), is kept with
    null scores and sorted last: both are deterministic, a rerun repeats them. The stage fails,
    without writing, only when those pairs pass `presort.max_unscored_share` of all pairs. A pair
    whose attempts run out (a judge that flaps) is not a refusal: it fails the run and names the
    two rule ids, so a true match never sits silently at the bottom, and a rerun is cheap because
    the call cache holds what was paid for. Nothing is written until every pair is dealt with, so
    a stop on the budget or a judge failure leaves no half-sorted queue.
    """

    def __init__(
        self,
        scorer: RulePairScorer,
        source: PresortSource,
        store: PresortStore,
        validator: PresortValidator,
        provenance: PresortProvenance,
    ) -> None:
        """Take the scorer, the input source, the output store, the validator and the parameters."""
        self._scorer = scorer
        self._source = source
        self._store = store
        self._validator = validator
        self._provenance = provenance

    def run(self) -> PresortMetrics:
        """Sort the queue and write it with the metrics.

        Raises:
            ReviewDecisionError: A decision names a rule id that is not in the corpus.
            UnscoredShareError: Too many pairs were left unscored.
            JudgeAttemptsExhaustedError: Every attempt of a call failed; the message names the
                two rule ids.
            BudgetExceededError: The judge budget is spent before every pair is answered.
            ReviewFileError: The queue is missing, or a review file is malformed.
            SchemaViolationError: A rules artifact is missing or breaks its schema.
        """
        inputs = self._source.read()
        texts = dict(zip(inputs.corpus.rule_ids, inputs.corpus.item_texts, strict=True))
        ReviewDecisionChecker(inputs.corpus).require_known_rules(inputs.decisions)
        limit = UnscoredLimit(
            len(inputs.queue) + len(inputs.decisions), self._provenance.presort.max_unscored_share
        )
        queue = self._sorted_queue(inputs.queue, limit)
        decisions = self._scored_decisions(inputs, texts, limit)
        metrics = self._build_metrics(queue, decisions, len(inputs.decisions))
        self._store.write_queue(queue)
        self._store.write_metrics(metrics)
        logger.info(
            "presort: %d queued pairs sorted by P(same) (%s of the two orders), %d unscored; "
            "%d decisions validated (%d in the candidate pairs), %d unscored; "
            "%d judge calls this run",
            len(queue),
            self._provenance.presort.combination.value,
            metrics.queue_unscored,
            len(decisions),
            sum(1 for decision in decisions if decision.baselines),
            metrics.decided_unscored,
            metrics.calls_this_run,
        )
        return metrics

    def _build_metrics(
        self, queue: Sequence[PresortedItem], decisions: Sequence[ScoredDecision], decided: int
    ) -> PresortMetrics:
        in_candidates = [decision for decision in decisions if decision.baselines]
        queue_scores = [NEVER_REMOVED if item.p_same is None else item.p_same for item in queue]
        usage = self._scorer.usage
        return PresortMetrics(
            judge=self._provenance.judge,
            labeling=self._provenance.labeling,
            presort=self._provenance.presort,
            prompt_version=RULE_PAIR_PROMPT_VERSION,
            queue_pairs=len(queue),
            queue_unscored=sum(1 for item in queue if item.p_same is None),
            decided_pairs=decided,
            decided_unscored=decided - len(decisions),
            cache_calls_total=usage.cache_calls_total,
            calls_this_run=usage.calls_this_run,
            transient_failures_this_run=usage.transient_failures,
            all_decided=self._validator.validate(decisions, queue_scores),
            in_candidates=(
                self._validator.validate(in_candidates, queue_scores) if in_candidates else None
            ),
        )

    def _sorted_queue(
        self, queue: Sequence[EntailmentReviewItem], limit: UnscoredLimit
    ) -> list[PresortedItem]:
        combination = self._provenance.presort.combination
        items = [
            PresortedItem.of(
                item,
                self._judge(item.rule_a, item.rule_b, (item.text_a, item.text_b), limit),
                combination,
            )
            for item in queue
        ]
        return sorted(items, key=self._sort_key)

    def _scored_decisions(
        self, inputs: PresortInputs, texts: dict[str, str], limit: UnscoredLimit
    ) -> list[ScoredDecision]:
        baselines = {
            (pair.rule_a, pair.rule_b): {
                COSINE_BASELINE: pair.cosine,
                NLI_BASELINE: min(pair.p_entail_ab, pair.p_entail_ba),
            }
            for pair in inputs.candidates
        }
        scored = []
        for decision in inputs.decisions:
            judgement = self._judge(
                decision.rule_a,
                decision.rule_b,
                (texts[decision.rule_a], texts[decision.rule_b]),
                limit,
            )
            if judgement is not None:
                scored.append(
                    ScoredDecision(
                        rule_a=decision.rule_a,
                        rule_b=decision.rule_b,
                        accept=decision.accept,
                        judgement=judgement,
                        baselines=baselines.get((decision.rule_a, decision.rule_b), {}),
                    )
                )
        return scored

    def _judge(
        self, rule_a: str, rule_b: str, texts: tuple[str, str], limit: UnscoredLimit
    ) -> PairJudgement | None:
        try:
            return self._scorer.score(*texts)
        except JudgeRejectedError:
            logger.warning("the judge refused the pair %s and %s", rule_a, rule_b)
            limit.record()
            return None
        except JudgeAttemptsExhaustedError as error:
            message = f"{rule_a} and {rule_b}: {error}"
            raise JudgeAttemptsExhaustedError(message) from error
        except VerdictLogprobError:
            logger.warning("the stored answer for %s and %s cannot be scored", rule_a, rule_b)
            limit.record()
            return None

    @staticmethod
    def _sort_key(item: PresortedItem) -> tuple[bool, float, float, str, str]:
        return (item.p_same is None, -(item.p_same or 0.0), -item.cosine, item.rule_a, item.rule_b)
