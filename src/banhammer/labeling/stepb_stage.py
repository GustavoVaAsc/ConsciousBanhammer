"""The Step-B comparison: a hosted judge's verdicts on the hit rules, scored on owner labels."""

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl

from banhammer.core.constants import Verdict
from banhammer.core.records import HumanVerdictLabel
from banhammer.labeling.dev_records import DevStratum
from banhammer.labeling.dev_selection import LabelledDraw
from banhammer.labeling.errors import (
    JudgeRejectedError,
    JudgeTruncatedError,
    StepAIncompleteError,
    VerdictCitationError,
    VerdictLogprobError,
)
from banhammer.labeling.hit_bakeoff_stage import UnansweredLimits
from banhammer.labeling.hit_detector import HIT_CALL_ERRORS, HitReading
from banhammer.labeling.stepb_judge import StepBJudge
from banhammer.labeling.stepb_records import (
    PairResult,
    StepBFailure,
    StepBProvenance,
    StepBReport,
)
from banhammer.labeling.stepb_scorer import count_prompt_cache, count_unanswered, score_results
from banhammer.labeling.stepb_store import StepBStore
from banhammer.labeling.two_step_judge import PAIR_ERRORS
from banhammer.labeling.unanswered_guard import UnansweredGuard
from banhammer.labeling.verdict_prompt import VerdictItem
from banhammer.labeling.verdict_step import VerdictResult

logger = logging.getLogger(__name__)

UNANSWERED_REMEDY = (
    "if the hosted judge refuses them for a known reason, such as pairs longer than its context, "
    "raise labeling.max_consecutive_invalid and labeling.max_invalid_share in params.yaml; "
    "otherwise the model, the provider, the prompt or the schema is wrong"
)


@dataclass(frozen=True)
class _Scanned:
    """A labelled pair with the rules Step A flagged for it."""

    item: VerdictItem
    hits: tuple[HitReading, ...]


@dataclass(frozen=True)
class _Owner:
    """The owner's verdict on a pair and the rules the owner cited."""

    verdict: Verdict
    rule_ids: tuple[str, ...]


class StepBStage:
    """Scores one hosted Step-B judge on the owner's labelled dev pairs.

    Step A is read, not run: the hits of each labelled pair come from the cached answers of the
    local judge, and a call missing there stops the run (`CacheMissError`). A pair with no hit is
    a pass, V0 with no call; for a pair with hits, the hosted judge gives the verdict on the hit
    rules, through its call cache and the dollar budget. The report holds ids and counts only
    (H12) and says what was spent. A pair that the hosted judge refuses or fails is left out of
    the scores and counted, and the two limits of `UnansweredGuard` stop a run whose model fails
    too many. Nothing is written when the run stops, a stop on the dollar cap included, and the
    calls already paid for stay in the call cache, so a rerun after a raised cap costs only
    what is new.

    The pairs are asked one at a time, in order, and the $30 cap depends on it: the budget
    reserves the most one call may cost before each call and nothing for calls in flight, so
    asking pairs concurrently could pass the cap (`tests/stages/test_stepb_bakeoff_entry_point.py`
    pins this).

    With `pair_limit` set, the run is a smoke test: of the labelled pairs with at least one hit,
    that many are drawn by seed and are the only ones asked and scored.
    """

    def __init__(
        self,
        judge: StepBJudge,
        store: StepBStore,
        provenance: StepBProvenance,
        limits: UnansweredLimits,
        subset_rng: np.random.Generator,
    ) -> None:
        """Take the two-step judge, the store, what the run is made with, the limits and the rng.

        `subset_rng` is used only when `provenance.pair_limit` is set.
        """
        self._judge = judge
        self._store = store
        self._provenance = provenance
        self._limits = limits
        self._subset_rng = subset_rng

    def run(
        self,
        items: pl.DataFrame,
        draw: Sequence[DevStratum],
        labels: Mapping[str, HumanVerdictLabel],
    ) -> StepBReport:
        """Judge the labelled pairs of `draw`, score them against `labels` and write the report.

        `items` has the columns `pair_id`, `ruleset_id`, `parent_text` and `text`, one row per
        pair.

        Raises:
            HitBakeoffInputError: No pair of the draw has a label, or a labelled pair is not in
                `items`. The message gives counts, never an id or a text.
            CacheMissError: A call of Step A is not in the call cache.
            StepAIncompleteError: A labelled pair has a cached Step-A answer that cannot be read.
            InvalidStreakError, InvalidShareError: Too many pairs were left unanswered.
            BudgetExceededError: The dollar cap is reached before every pair is asked.
            JudgeError: A call failed in a way that stops the run (no key, no credit).
        """
        selection = LabelledDraw(draw, labels)
        scanned = self._scan(selection.ordered(items))
        chosen = self._chosen(scanned)
        results, answers = self._judge_pairs(chosen, selection)
        usage = self._judge.usage
        report = StepBReport(
            **self._provenance.model_dump(),
            draw_pairs=selection.draw_pairs,
            skipped_pairs=selection.skipped_pairs,
            unlabelled_pairs=selection.unlabelled_pairs,
            scanned_pairs=len(scanned),
            hit_pairs=sum(bool(pair.hits) for pair in scanned),
            evaluated_pairs=len(results),
            step_b_pairs=sum(bool(result.hit_rule_ids) for result in results),
            unanswered=count_unanswered(results),
            scores=score_results(results),
            answers_from_cache=sum(answer.from_cache for answer in answers),
            answers_from_judge=sum(not answer.from_cache for answer in answers),
            transient_failures=usage.transient_failures,
            cost_usd_this_run=usage.calls_this_run,
            cost_usd_total=usage.cache_calls_total,
            prompt_cache=count_prompt_cache(answers),
            results=tuple(results),
        )
        path = self._store.write_report(report)
        logger.info(
            "step-b bake-off %s via %s: %d pairs scored, %d asked, %d unanswered, "
            "%.4f USD this run, %.4f USD in all, report %s",
            report.model,
            report.provider,
            report.evaluated_pairs,
            report.step_b_pairs,
            sum(result.failure is not None for result in results),
            report.cost_usd_this_run,
            report.cost_usd_total,
            path.name,
        )
        return report

    def _scan(self, ordered: pl.DataFrame) -> list[_Scanned]:
        scanned: list[_Scanned] = []
        unanswered = 0
        for record in ordered.iter_rows(named=True):
            item = VerdictItem.from_row(record)
            try:
                scanned.append(_Scanned(item, self._judge.hits(item)))
            except HIT_CALL_ERRORS:
                unanswered += 1
        if unanswered:
            message = (
                f"{unanswered} of {ordered.height} labelled pairs have no readable Step-A answer "
                "in the call cache: refill it with labeling_hit_bakeoff before comparing"
            )
            raise StepAIncompleteError(message)
        return scanned

    def _chosen(self, scanned: list[_Scanned]) -> list[_Scanned]:
        limit = self._provenance.pair_limit
        if limit is None:
            return scanned
        with_hits = [pair for pair in scanned if pair.hits]
        drawn = np.sort(self._subset_rng.permutation(len(with_hits))[:limit])
        return [with_hits[index] for index in drawn]

    def _judge_pairs(
        self, chosen: Sequence[_Scanned], selection: LabelledDraw
    ) -> tuple[list[PairResult], list[VerdictResult]]:
        guard = UnansweredGuard(
            sum(bool(pair.hits) for pair in chosen),
            self._limits.max_consecutive,
            self._limits.max_share,
            subject="pairs",
            remedy=UNANSWERED_REMEDY,
        )
        results: list[PairResult] = []
        answers: list[VerdictResult] = []
        for pair in chosen:
            owner = _Owner(
                selection.verdict_of(pair.item.pair_id), selection.rule_ids_of(pair.item.pair_id)
            )
            if not pair.hits:
                results.append(_result(pair, owner, Verdict.V0, (), None))
                continue
            try:
                answered = self._judge.verdict(pair.item, pair.hits)
            except PAIR_ERRORS as failure:
                results.append(_result(pair, owner, None, (), _failure_of(failure)))
                guard.record(unanswered=True)
                continue
            guard.record(unanswered=False)
            answers.append(answered)
            results.append(
                _result(pair, owner, answered.answer.verdict, answered.answer.rule_ids, None)
            )
        return results, answers


def _result(
    pair: _Scanned,
    owner: _Owner,
    verdict: Verdict | None,
    rule_ids: tuple[str, ...],
    failure: StepBFailure | None,
) -> PairResult:
    return PairResult(
        pair_id=pair.item.pair_id,
        owner_verdict=owner.verdict,
        owner_rule_ids=owner.rule_ids,
        hit_rule_ids=tuple(hit.rule_id for hit in pair.hits),
        verdict=verdict,
        rule_ids=rule_ids,
        failure=failure,
    )


def _failure_of(failure: Exception) -> StepBFailure:
    if isinstance(failure, JudgeRejectedError):
        return StepBFailure.REFUSED
    if isinstance(failure, JudgeTruncatedError):
        return StepBFailure.TRUNCATED
    if isinstance(failure, VerdictLogprobError):
        return StepBFailure.LOGPROB_ERROR
    if isinstance(failure, VerdictCitationError):
        return StepBFailure.CITATION_ERROR
    return StepBFailure.FAILED
