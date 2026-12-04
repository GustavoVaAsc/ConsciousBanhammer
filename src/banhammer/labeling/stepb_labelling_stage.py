"""Stage "labeling_stepb": the hosted Step-B label of every pair with a hit, by two models (D43)."""

import logging
from collections.abc import Iterable, Sequence
from contextlib import closing

from banhammer.labeling.constants import SpotCheckGroup
from banhammer.labeling.hit_bakeoff_stage import UnansweredLimits
from banhammer.labeling.pair_scope import ScopedPair
from banhammer.labeling.spot_check import SpotCheckQueue
from banhammer.labeling.stepb_labelling_metrics import (
    count_agreement,
    count_final_verdicts,
    count_model_run,
)
from banhammer.labeling.stepb_labelling_records import (
    PairLabel,
    SpotCheckItem,
    StepBLabellingProvenance,
    StepBLabellingReport,
)
from banhammer.labeling.stepb_labelling_store import StepBLabellingStore
from banhammer.labeling.stepb_labels import labels_frame, panel_label, pass_label
from banhammer.labeling.stepb_panel import PanelAnswer, StepBPanel
from banhammer.labeling.stepb_stage import UNANSWERED_REMEDY
from banhammer.labeling.unanswered_guard import UnansweredGuard
from banhammer.labeling.verdict_step import VerdictResult

logger = logging.getLogger(__name__)


class StepBLabellingStage:
    """Labels each pair with a hit by the lead model and a second opinion, and writes the files.

    A pair with no hit rule is V0 from both models with no call. For a pair with hits the lead
    model gives the label (verdict, severity and cited rule) and the second model an opinion on
    the same prompt, through the shared call cache and dollar budget. A pair the lead refuses or
    fails keeps its row with no final label and its reason, and is never a pass; the second
    model's failures are marked the same way. Each model has its own `UnansweredGuard`, so the
    two limits on pairs left unanswered stop a run whose lead or second model fails too many.

    The pairs are asked from `stepb_labelling.concurrency` threads at once (`StepBPanel`), and
    the dollar cap holds because every call reserves the most one call may cost from the budget
    before it is sent. The answers are used in the order of the pairs, whatever order the calls
    finish in, so the files do not depend on it, and the unanswered limits see the pairs in the
    order a serial run would. When the run stops (the cap, a failure that stops the run, a limit
    on unanswered pairs) no new pair is asked and the calls in flight finish and reach the call
    cache before the error is raised. A refusal of the cap that other calls' holds caused halts
    the run for good, so a concurrent run can stop up to `concurrency - 1` calls' worth of
    `openrouter.max_call_cost_usd` before the cap, which a rerun spends. Nothing is written when
    the run stops, a stop on the cap included, and the calls already paid for stay in the call
    cache, so a rerun after a raised cap costs only what is new. The labels are written first,
    the spot-check queue next and the metrics last, so the metrics' presence means all three are
    whole. The files hold ids, labels and numbers only (H12).
    """

    def __init__(
        self,
        panel: StepBPanel,
        queue: SpotCheckQueue,
        store: StepBLabellingStore,
        provenance: StepBLabellingProvenance,
        limits: UnansweredLimits,
    ) -> None:
        """Take the panel, the queue, the store, what the run is made with and the limits."""
        self._panel = panel
        self._queue = queue
        self._store = store
        self._provenance = provenance
        self._limits = limits

    def run(self, pairs: Sequence[ScopedPair], pool_pairs: int) -> StepBLabellingReport:
        """Label `pairs`, which are `pool_pairs` or a drawn part of them, and write the files.

        Raises:
            InvalidStreakError, InvalidShareError: A model left too many pairs unanswered.
            BudgetExceededError: The dollar cap is reached before every pair is asked.
            JudgeError: A call failed in a way that stops the run (no key, no credit, a reply
                from another provider).
            MessageSchemaError: The labels break their schema.
        """
        labels, answers = self._label(pairs)
        queue = self._queue.build(labels)
        report = self._report(labels, answers, queue, pool_pairs)
        self._store.write_labels(labels_frame(labels, self._provenance))
        self._store.write_spot_check(queue)
        self._store.write_metrics(report)
        logger.info(
            "step-b labelling: %d pairs, %d asked, %d labelled, %d without a lead label, "
            "%d disagreements, %.4f USD this run, %.4f USD in all",
            report.pairs,
            report.hit_pairs,
            report.labelled_pairs,
            report.unlabelled_pairs,
            report.spot_check_disagreements,
            report.cost_usd_this_run,
            report.cost_usd_total,
        )
        return report

    def _label(self, pairs: Sequence[ScopedPair]) -> tuple[list[PairLabel], list[PanelAnswer]]:
        asked = sum(bool(pair.hits) for pair in pairs)
        lead_guard = self._guard(asked, self._provenance.lead.model)
        second_guard = self._guard(asked, self._provenance.second.model)
        labels: list[PairLabel] = []
        answers: list[PanelAnswer] = []
        with closing(self._panel.ask_each([pair for pair in pairs if pair.hits])) as asked_pairs:
            asked_answers = iter(asked_pairs)
            for pair in pairs:
                if not pair.hits:
                    labels.append(pass_label(pair.item.pair_id))
                    continue
                answer = next(asked_answers)
                lead_guard.record(unanswered=answer.lead.result is None)
                second_guard.record(unanswered=answer.second.result is None)
                answers.append(answer)
                labels.append(panel_label(pair.item.pair_id, pair.hits, answer))
        return labels, answers

    def _guard(self, asked: int, model: str) -> UnansweredGuard:
        return UnansweredGuard(
            asked,
            self._limits.max_consecutive,
            self._limits.max_share,
            subject=f"pairs asked of {model}",
            remedy=UNANSWERED_REMEDY,
        )

    def _report(
        self,
        labels: Sequence[PairLabel],
        answers: Sequence[PanelAnswer],
        queue: Sequence[SpotCheckItem],
        pool_pairs: int,
    ) -> StepBLabellingReport:
        asked = [label for label in labels if label.hit_rule_ids]
        labelled = sum(label.verdict is not None for label in labels)
        return StepBLabellingReport(
            **self._provenance.model_dump(),
            pool_pairs=pool_pairs,
            pairs=len(labels),
            hit_pairs=len(asked),
            no_hit_pairs=len(labels) - len(asked),
            labelled_pairs=labelled,
            unlabelled_pairs=len(labels) - labelled,
            final_verdicts=count_final_verdicts(labels),
            lead_run=count_model_run(
                [label.verdict for label in asked],
                [label.lead_failure for label in asked],
                _results(answer.lead.result for answer in answers),
                self._panel.lead_usage.transient_failures,
            ),
            second_run=count_model_run(
                [label.second_verdict for label in asked],
                [label.second_failure for label in asked],
                _results(answer.second.result for answer in answers),
                self._panel.second_usage.transient_failures,
            ),
            agreement=count_agreement(labels),
            cost_usd_this_run=self._panel.cost_usd_this_run,
            cost_usd_total=self._panel.cost_usd_total,
            spot_check_disagreements=_in_group(queue, SpotCheckGroup.DISAGREE),
            spot_check_detail_differs=_in_group(queue, SpotCheckGroup.DETAIL_DIFFERS),
            spot_check_unlabelled=_in_group(queue, SpotCheckGroup.UNLABELLED),
            spot_check_agreed=_in_group(queue, SpotCheckGroup.AGREE),
        )


def _in_group(queue: Sequence[SpotCheckItem], group: SpotCheckGroup) -> int:
    return sum(item.group is group for item in queue)


def _results(results: Iterable[VerdictResult | None]) -> list[VerdictResult]:
    return [result for result in results if result is not None]
