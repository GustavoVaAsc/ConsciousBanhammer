"""The bake-off of the hit detector: Step A alone, scored on the owner's dev labels (D43)."""

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

import polars as pl

from banhammer.core.constants import Verdict
from banhammer.core.records import HumanVerdictLabel
from banhammer.labeling.constants import PAIR_ID_COLUMN, RULESET_ID_COLUMN
from banhammer.labeling.dev_records import DevSource, DevStratum
from banhammer.labeling.errors import (
    HitBakeoffInputError,
    JudgeTruncatedError,
    VerdictLogprobError,
)
from banhammer.labeling.hit_bakeoff_records import (
    HitBakeoffProvenance,
    HitBakeoffReport,
    UnansweredCounts,
)
from banhammer.labeling.hit_bakeoff_scorer import BakeoffScorer, ScannedPair
from banhammer.labeling.hit_bakeoff_store import HitBakeoffStore
from banhammer.labeling.hit_detector import HIT_CALL_ERRORS, HitDetector
from banhammer.labeling.unanswered_guard import UnansweredGuard
from banhammer.labeling.verdict_prompt import VerdictItem

logger = logging.getLogger(__name__)

UNANSWERED_REMEDY = (
    "if the judge refuses them for a known reason, such as pairs longer than its context, raise "
    "labeling.max_consecutive_invalid and labeling.max_invalid_share in params.yaml; otherwise "
    "the judge, the prompt or the schema is wrong"
)


class UnansweredReason(StrEnum):
    """Why a labelled pair was left unanswered."""

    TRUNCATED = "truncated"
    LOGPROB_ERROR = "logprob_error"
    FAILED = "failed"


@dataclass(frozen=True)
class UnansweredPair:
    """A labelled pair the judge left unanswered: its half, the owner's call and the reason."""

    half: DevSource
    violation: bool
    reason: UnansweredReason


@dataclass(frozen=True)
class UnansweredLimits:
    """How many pairs the judge may leave unanswered: in a row, and as a share of all."""

    max_consecutive: int
    max_share: float


class HitBakeoffStage:
    """Asks the hit detector about the owner's labelled dev pairs and scores it on those labels.

    The pairs are those of the owner's dev draw that have a resolved label which is not
    "can't judge" (the last record of a pair is in force, see `HumanLabelReader`). Only Step A
    runs, for the variant and model of the detector, through the judge client, the call cache and
    the budget it was given, so no verdict call is made and no Stage-1 label is written. The
    report goes to the `HitBakeoffStore` and holds ids and counts only (H12). A pair the judge
    refuses or fails is left out of the scores and counted, and the two limits of
    `UnansweredGuard` stop a run whose judge or prompt fails too many. Nothing is written when
    the run stops, and the calls already paid for stay in the call cache. The variant is the one
    of the detector (`hit_bakeoff.hit_variant`); Stage 1 under the `evidence` variant would write
    quotes of message text into `verdict_calls.jsonl`, which must then be treated as private
    message text, as must the cache of this stage when it runs `evidence`.
    """

    def __init__(
        self,
        detector: HitDetector,
        scorer: BakeoffScorer,
        store: HitBakeoffStore,
        provenance: HitBakeoffProvenance,
        limits: UnansweredLimits,
    ) -> None:
        """Take the detector, the scorer, the store, what the run is made with and the limits."""
        self._detector = detector
        self._scorer = scorer
        self._store = store
        self._provenance = provenance
        self._limits = limits

    def run(
        self,
        items: pl.DataFrame,
        draw: Sequence[DevStratum],
        labels: Mapping[str, HumanVerdictLabel],
    ) -> HitBakeoffReport:
        """Scan the labelled pairs of `draw`, score them and write the report.

        `items` has the columns `pair_id`, `ruleset_id`, `parent_text` and `text`, one row per
        pair, and `labels` holds the resolved record of each labelled pair.

        Raises:
            HitBakeoffInputError: No pair of the draw has a label, or a labelled pair is not
                in `items`. The message gives counts, never an id or a text.
            InvalidStreakError: Too many pairs in a row were left unanswered.
            InvalidShareError: The unanswered pairs are above the share allowed.
            BudgetExceededError: The bake-off budget is spent before every pair is scanned.
            JudgeError: A call failed in a way that stops the run (no judge, a bad key).
        """
        halves = {stratum.pair_id: stratum.source for stratum in draw}
        skipped = sorted(pair_id for pair_id in halves if _is_skipped(labels, pair_id))
        labelled = sorted(pair_id for pair_id in halves if _is_labelled(labels, pair_id))
        if not labelled:
            message = (
                f"no pair of the dev draw has an owner label (the draw has {len(halves)} pairs): "
                "check that labeling_dev_export ran and that the file of the owner's labels is "
                "in the directory dev_export.draw_dir"
            )
            raise HitBakeoffInputError(message)
        scanned, unanswered = self._scan(self._ordered(items, labelled), halves, labels)
        counts = _count(unanswered)
        scores = self._scorer.score(scanned)
        usage = self._detector.usage
        report = HitBakeoffReport(
            **self._provenance.model_dump(),
            thresholds=self._scorer.thresholds,
            draw_pairs=len(halves),
            skipped_pairs=len(skipped),
            unlabelled_pairs=len(halves) - len(labelled) - len(skipped),
            unanswered=counts,
            scored_pairs=len(scanned),
            violation_pairs=scores.overall.violations,
            cache_calls_total=usage.cache_calls_total,
            calls_this_run=usage.calls_this_run,
            overall=scores.overall,
            by_half=scores.by_half,
            false_positive_hits=scores.false_positive_hits,
        )
        path = self._store.write_report(report)
        logger.info(
            "hit bake-off %s on %s: %d pairs scored, %d unanswered, %d calls this run, report %s",
            report.hit_variant.value,
            report.model,
            report.scored_pairs,
            counts.truncated + counts.failed + counts.logprob_error,
            int(report.calls_this_run),
            path.name,
        )
        return report

    @staticmethod
    def _ordered(items: pl.DataFrame, pair_ids: Sequence[str]) -> pl.DataFrame:
        chosen = items.filter(pl.col(PAIR_ID_COLUMN).is_in(pair_ids))
        missing = len(pair_ids) - chosen.height
        if missing:
            message = f"{missing} pair(s) of the dev draw with an owner label are not in the pairs"
            raise HitBakeoffInputError(message)
        return chosen.sort(RULESET_ID_COLUMN, PAIR_ID_COLUMN)

    def _scan(
        self,
        ordered: pl.DataFrame,
        halves: Mapping[str, DevSource],
        labels: Mapping[str, HumanVerdictLabel],
    ) -> tuple[list[ScannedPair], list[UnansweredPair]]:
        guard = UnansweredGuard(
            ordered.height,
            self._limits.max_consecutive,
            self._limits.max_share,
            subject="pairs",
            remedy=UNANSWERED_REMEDY,
        )
        scanned: list[ScannedPair] = []
        unanswered: list[UnansweredPair] = []
        for record in ordered.iter_rows(named=True):
            item = VerdictItem.from_row(record)
            try:
                scan = self._detector.detect(item)
            except HIT_CALL_ERRORS as failure:
                unanswered.append(
                    UnansweredPair(
                        half=halves[item.pair_id],
                        violation=_is_violation(labels, item.pair_id),
                        reason=_reason_of(failure),
                    )
                )
                guard.record(unanswered=True)
                continue
            guard.record(unanswered=False)
            scanned.append(
                ScannedPair(
                    pair_id=item.pair_id,
                    half=halves[item.pair_id],
                    violation=_is_violation(labels, item.pair_id),
                    readings=scan.readings,
                )
            )
        return scanned, unanswered


def _is_violation(labels: Mapping[str, HumanVerdictLabel], pair_id: str) -> bool:
    return labels[pair_id].verdict is not Verdict.V0


def _reason_of(failure: Exception) -> UnansweredReason:
    if isinstance(failure, JudgeTruncatedError):
        return UnansweredReason.TRUNCATED
    if isinstance(failure, VerdictLogprobError):
        return UnansweredReason.LOGPROB_ERROR
    return UnansweredReason.FAILED


def _with_reason(unanswered: Sequence[UnansweredPair], reason: UnansweredReason) -> int:
    return sum(pair.reason is reason for pair in unanswered)


def _count(unanswered: Sequence[UnansweredPair]) -> UnansweredCounts:
    return UnansweredCounts(
        truncated=_with_reason(unanswered, UnansweredReason.TRUNCATED),
        failed=_with_reason(unanswered, UnansweredReason.FAILED),
        logprob_error=_with_reason(unanswered, UnansweredReason.LOGPROB_ERROR),
        violations=sum(pair.violation for pair in unanswered),
        clean=sum(not pair.violation for pair in unanswered),
        by_half={half: sum(pair.half is half for pair in unanswered) for half in DevSource},
    )


def _is_skipped(labels: Mapping[str, HumanVerdictLabel], pair_id: str) -> bool:
    return pair_id in labels and labels[pair_id].skipped


def _is_labelled(labels: Mapping[str, HumanVerdictLabel], pair_id: str) -> bool:
    return pair_id in labels and not labels[pair_id].skipped
