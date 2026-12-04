"""Two hosted models asked for the Step-B verdict of one pair: the lead and a second opinion."""

from collections.abc import Generator, Sequence
from dataclasses import dataclass

from banhammer.labeling.budget import Budget
from banhammer.labeling.hit_detector import HitReading
from banhammer.labeling.judge_client import JudgeUsage
from banhammer.labeling.ordered_workers import OrderedWorkers
from banhammer.labeling.pair_scope import ScopedPair
from banhammer.labeling.stepb_failure import failure_of
from banhammer.labeling.stepb_records import StepBFailure
from banhammer.labeling.two_step_judge import PAIR_ERRORS
from banhammer.labeling.verdict_prompt import ShuffleSeeder, VerdictItem
from banhammer.labeling.verdict_step import VerdictResult, VerdictStep


@dataclass(frozen=True)
class ModelAnswer:
    """What one model made of a pair: its checked answer, or the reason there is none."""

    result: VerdictResult | None
    failure: StepBFailure | None


@dataclass(frozen=True)
class PanelAnswer:
    """The answers of the lead model and of the second opinion for one pair."""

    lead: ModelAnswer
    second: ModelAnswer


class StepBPanel:
    """Asks the lead model and then the second one for the verdict of a pair on its hit rules.

    Each model has its own `VerdictStep`, so its own pin, request and cache keys, but the hit
    rules, their shuffle (a seed of the pair id, as in Stage 1, D17) and so the prompt text are
    the same for both. The two are asked one after the other for a pair, and the steps are
    meant to share one call cache and the one dollar `budget` given here, which is also where the
    dollars of the run are read from, so the cap holds over both. A pair a
    model refuses or fails is left without an answer for that model alone and the other is still
    asked, so each model's failures are counted on their own. A stop of the run (the dollar
    cap, no key, a reply from another provider) is not caught.

    `ask_each` asks many pairs from up to `workers` threads at once, one pair per thread, so as
    many calls are in flight. The dollar cap holds because every call reserves the most one call
    may cost from the shared budget before it is sent (`Budget.reservation`), and the call cache
    and the clients serialize their writes.
    """

    def __init__(
        self,
        lead: VerdictStep,
        second: VerdictStep,
        seeder: ShuffleSeeder,
        budget: Budget,
        workers: OrderedWorkers,
    ) -> None:
        """Take the two steps, the shuffle seeder, the shared budget and the threads to ask with."""
        self._lead = lead
        self._second = second
        self._seeder = seeder
        self._budget = budget
        self._workers = workers

    @property
    def cost_usd_this_run(self) -> float:
        """What this run was charged for both models together, from the shared budget."""
        return self._budget.spent_this_run

    @property
    def cost_usd_total(self) -> float:
        """What the shared budget holds, the ledger's total over every run and model."""
        return self._budget.spent

    @property
    def lead_usage(self) -> JudgeUsage:
        """What the lead model's client reports; use `cost_usd_*` for the dollars."""
        return self._lead.usage

    @property
    def second_usage(self) -> JudgeUsage:
        """What the second model's client reports; use `cost_usd_*` for the dollars."""
        return self._second.usage

    def ask(self, item: VerdictItem, hits: Sequence[HitReading]) -> PanelAnswer:
        """The verdict of both models on `hits` of `item`.

        Raises:
            BudgetExceededError: The dollar cap is reached before a call.
            JudgeError: A call failed in a way that stops the run (no key, no credit, a reply
                from another provider).
        """
        seed = self._seeder.seed(item.pair_id)
        return PanelAnswer(
            lead=_ask(self._lead, item, hits, seed), second=_ask(self._second, item, hits, seed)
        )

    def ask_each(self, pairs: Sequence[ScopedPair]) -> Generator[PanelAnswer, None, None]:
        """The answers for `pairs`, in their order, with the pairs asked concurrently.

        The iterator must be closed when it is not run to the end (`contextlib.closing`): closing
        it starts no new pair and waits for the calls in flight, so every call that was paid for
        is in the ledger when it returns. A failure that stops the run is raised from the
        iterator at the pair it belongs to, after the answers of the pairs before it.

        Raises:
            BudgetExceededError: The dollar cap is reached before a call.
            JudgeError: A call failed in a way that stops the run (no key, no credit, a reply
                from another provider).
        """
        return self._workers.map(self._ask_scoped, pairs)

    def _ask_scoped(self, pair: ScopedPair) -> PanelAnswer:
        return self.ask(pair.item, pair.hits)


def _ask(
    step: VerdictStep, item: VerdictItem, hits: Sequence[HitReading], seed: int
) -> ModelAnswer:
    try:
        return ModelAnswer(step.ask(item, hits, seed), None)
    except PAIR_ERRORS as failure:
        return ModelAnswer(None, failure_of(failure))
