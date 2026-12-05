"""Stage "labeling_synthetic_check": which synthetic examples the hosted Step-B panel confirms."""

import logging
from collections.abc import Sequence
from contextlib import closing

from banhammer.labeling.errors import SyntheticExampleError
from banhammer.labeling.hit_bakeoff_stage import UnansweredLimits
from banhammer.labeling.stepb_labelling_metrics import count_agreement, count_model_run
from banhammer.labeling.stepb_labels import panel_label
from banhammer.labeling.stepb_panel import PanelAnswer, StepBPanel
from banhammer.labeling.stepb_stage import UNANSWERED_REMEDY
from banhammer.labeling.synthetic_outcomes import CheckedExample, check_example
from banhammer.labeling.synthetic_records import (
    SyntheticCheckProvenance,
    SyntheticCheckReport,
    SyntheticExample,
)
from banhammer.labeling.synthetic_report import (
    count_outcomes,
    counts_by,
    dropped_of,
    group_counts,
)
from banhammer.labeling.synthetic_screen import Screening, SyntheticScreen
from banhammer.labeling.synthetic_store import SyntheticStore
from banhammer.labeling.unanswered_guard import UnansweredGuard

logger = logging.getLogger(__name__)


class SyntheticCheckStage:
    """Asks the two-model panel about each synthetic example and keeps those both confirm.

    Before any call `SyntheticScreen` leaves out the examples the minors guard flags and those
    that hold a chat-template marker or a rule id of their own ruleset: they are never sent, and
    are counted in the report (`minor_excluded`, `suspected_injection`) and listed by id in the
    dropped file. Each other example goes to `StepBPanel` with every rule of its ruleset as a
    hit (`SyntheticScope`), so the models choose the rule themselves. An example is kept only
    when both models give its `target_verdict` and cite its `rule_id` among their cited rules;
    a kept example is written as it was read, so it keeps its own `target_severity`, and the
    severity of the models is not compared. An example a model refuses, or answers outside the
    schema, is dropped as having no answer, never kept. The two `UnansweredGuard` limits stop a
    run whose models fail too many. With an `example_limit` only the first N examples of the
    file, in file order, are checked.

    The examples are asked from `synthetic_check.concurrency` threads at once and the answers are
    used in the order of the examples, as in `StepBLabellingStage`, whose rules about the dollar
    cap, a stop of the run and the calls in flight apply unchanged: nothing is written when the
    run stops, and the calls already paid for stay in the call cache, so a rerun costs only what
    is new. The kept examples are written first, the dropped ids next and the metrics last, so
    the metrics' presence means all three are whole. Only the kept file holds message text.
    """

    def __init__(
        self,
        panel: StepBPanel,
        screen: SyntheticScreen,
        store: SyntheticStore,
        provenance: SyntheticCheckProvenance,
        limits: UnansweredLimits,
    ) -> None:
        """Take the panel, the screen, the output store, what the run is made with, the limits."""
        self._panel = panel
        self._screen = screen
        self._store = store
        self._provenance = provenance
        self._limits = limits

    def run(self, all_examples: Sequence[SyntheticExample]) -> SyntheticCheckReport:
        """Check the examples, or the first N under an `example_limit`, and write the files.

        Raises:
            SyntheticExampleError: There are no examples, or one names an unknown ruleset or rule.
            InvalidStreakError, InvalidShareError: A model left too many examples unanswered.
            BudgetExceededError: The dollar cap is reached before every example is asked.
            JudgeError: A call failed in a way that stops the run (no key, no credit, a reply
                from another provider).
        """
        examples = all_examples[: self._provenance.example_limit]
        if not examples:
            message = "there are no synthetic examples to check"
            raise SyntheticExampleError(message)
        screening = self._screen.split(examples)
        checked, answers = self._check(screening)
        report = self._report(len(all_examples), screening, checked, answers)
        self._store.write_kept([item.example for item in checked if item.kept])
        self._store.write_dropped(dropped_of(examples, checked, screening.screened_out))
        self._store.write_metrics(report)
        logger.info(
            "synthetic check: %d examples, %d kept, %d dropped, %.4f USD this run, %.4f USD in all",
            report.overall.examples,
            report.overall.kept,
            report.overall.dropped,
            report.cost_usd_this_run,
            report.cost_usd_total,
        )
        return report

    def _check(self, screening: Screening) -> tuple[list[CheckedExample], list[PanelAnswer]]:
        lead_guard = self._guard(len(screening.pairs), self._provenance.lead.model)
        second_guard = self._guard(len(screening.pairs), self._provenance.second.model)
        checked: list[CheckedExample] = []
        answers: list[PanelAnswer] = []
        with closing(self._panel.ask_each(screening.pairs)) as asked:
            for example, pair, answer in zip(
                screening.sendable, screening.pairs, asked, strict=True
            ):
                lead_guard.record(unanswered=answer.lead.result is None)
                second_guard.record(unanswered=answer.second.result is None)
                answers.append(answer)
                checked.append(
                    check_example(example, panel_label(example.example_id, pair.hits, answer))
                )
        return checked, answers

    def _guard(self, asked: int, model: str) -> UnansweredGuard:
        return UnansweredGuard(
            asked,
            self._limits.max_consecutive,
            self._limits.max_share,
            subject=f"examples asked of {model}",
            remedy=UNANSWERED_REMEDY,
        )

    def _report(
        self,
        file_examples: int,
        screening: Screening,
        checked: Sequence[CheckedExample],
        answers: Sequence[PanelAnswer],
    ) -> SyntheticCheckReport:
        screened = screening.screened_out
        return SyntheticCheckReport(
            **self._provenance.model_dump(),
            file_examples=file_examples,
            overall=group_counts(checked, screened),
            by_language=counts_by(checked, screened, lambda example: example.language.value),
            by_verdict=counts_by(checked, screened, lambda example: example.target_verdict.value),
            lead_outcomes=count_outcomes([item.lead for item in checked]),
            second_outcomes=count_outcomes([item.second for item in checked]),
            agreement=count_agreement([item.label for item in checked]),
            lead_run=count_model_run(
                [item.label.verdict for item in checked],
                [item.label.lead_failure for item in checked],
                [a.lead.result for a in answers if a.lead.result is not None],
                self._panel.lead_usage.transient_failures,
            ),
            second_run=count_model_run(
                [item.label.second_verdict for item in checked],
                [item.label.second_failure for item in checked],
                [a.second.result for a in answers if a.second.result is not None],
                self._panel.second_usage.transient_failures,
            ),
            cost_usd_this_run=self._panel.cost_usd_this_run,
            cost_usd_total=self._panel.cost_usd_total,
        )
