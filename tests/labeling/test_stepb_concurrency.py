import json
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from banhammer.labeling import (
    Budget,
    BudgetExceededError,
    CachedCall,
    InvalidStreakError,
    JudgeCompletion,
    JudgeRequest,
    JudgeUnavailableError,
    PairScope,
    SpotCheckQueue,
    StepBLabellingReport,
    StepBLabellingStage,
    StepBLabellingStore,
    UnansweredLimits,
)
from judge_double import FakeJudgeBackend
from stage1_double import target_of, two_step_backend, verdict_answer
from stepb_double import items_frame, panel_for, provenance, stage1_hits

PAIRS = 14
TEXTS = {f"alpha|m{number:02d}": f"<t{number:02d}>" for number in range(PAIRS)}
HITS: dict[str, list[str] | None] = {pair_id: ["alpha-01"] for pair_id in TEXTS}
HITS["alpha|m05"] = []
LEAD_VERDICTS = ("V1", "V2", "V3")
SECOND_VERDICTS = ("V1", "V3", "V2", "V1")
CALL_COST = 0.0123456789
NO_LIMIT = UnansweredLimits(100, 1.0)


def answers_of(verdicts: tuple[str, ...]) -> dict[str, str]:
    return {
        text: verdict_answer(verdicts[number % len(verdicts)], 1, ["alpha-01"])
        for number, text in enumerate(TEXTS.values())
    }


@dataclass
class Watched:
    """Wraps a backend: a delay by target text, a gate, a cost, and what ran at the same time."""

    inner: FakeJudgeBackend
    delay: Callable[[str], float] = lambda _text: 0.0
    cost: float = CALL_COST
    gate: threading.Event | None = None
    fail_with: Exception | None = None
    fail_after: int | None = None
    fail_text: str | None = None
    gate_text: str | None = None
    observe: Callable[[], None] | None = None
    started: int = 0
    completed: int = 0
    active: int = 0
    peak: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def requests(self) -> list[JudgeRequest]:
        return self.inner.requests

    def ensure_ready(self) -> None:
        self.inner.ensure_ready()

    def close(self) -> None:
        self.inner.close()

    def complete(self, request: JudgeRequest) -> JudgeCompletion:
        with self.lock:
            self.started += 1
            number = self.started
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            if self.observe is not None:
                self.observe()
            text = target_of(request)
            if self.gate is not None and self.gate_text in {None, text}:
                self.gate.wait(timeout=5)
            time.sleep(self.delay(text))
            if self.fail_with is not None and (
                text == self.fail_text if self.fail_text else number > (self.fail_after or 0)
            ):
                raise self.fail_with
            completion = self.inner.complete(request)
        finally:
            with self.lock:
                self.active -= 1
        with self.lock:
            self.completed += 1
        return completion.model_copy(update={"cost": self.cost})


def watched(answers: dict[str, str], **options: Any) -> Watched:
    return Watched(two_step_backend(lambda *_: 0.9, answers=answers), **options)


@dataclass(frozen=True)
class Options:
    budget: Budget | None = None
    limits: UnansweredLimits = NO_LIMIT


def run(
    tmp_path: Path,
    lead: Watched,
    second: Watched,
    concurrency: int,
    options: Options = Options(),
) -> StepBLabellingReport:
    panel, cache = panel_for(tmp_path, lead, second, options.budget, concurrency)
    stage = StepBLabellingStage(
        panel,
        SpotCheckQueue(5, np.random.default_rng(0)),
        StepBLabellingStore(tmp_path / "out"),
        provenance(),
        options.limits,
    )
    items = items_frame(TEXTS)
    try:
        scoped = PairScope(None, np.random.default_rng(0)).select(items, stage1_hits(HITS))
        return stage.run(scoped, items.height)
    finally:
        cache.close()


def ledger(tmp_path: Path) -> list[CachedCall]:
    return [
        CachedCall.model_validate_json(line)
        for line in (tmp_path / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
    ]


def reversed_delay(text: str) -> float:
    return (PAIRS - int(text.strip("<t>"))) * 0.004


def test_the_files_are_the_same_for_one_thread_and_eight_whatever_order_the_calls_finish_in(
    tmp_path: Path,
) -> None:
    outputs = []
    for concurrency, delay in ((1, lambda _text: 0.0), (8, reversed_delay)):
        directory = tmp_path / f"c{concurrency}"
        directory.mkdir()
        lead = watched(answers_of(LEAD_VERDICTS), delay=delay)
        second = watched(answers_of(SECOND_VERDICTS), delay=delay)
        report = run(directory, lead, second, concurrency)
        out = directory / "out"
        outputs.append(
            (
                pl.read_parquet(out / "stepb_labels.parquet"),
                (out / "stepb_spot_check.jsonl").read_text(encoding="utf-8"),
                (out / "stepb_labelling_metrics.json").read_text(encoding="utf-8"),
                report.cost_usd_this_run,
                len(ledger(directory)),
            )
        )
    serial, concurrent = outputs
    assert serial[0].equals(concurrent[0])
    assert serial[1:] == concurrent[1:]
    assert serial[0]["pair_id"].to_list() == list(TEXTS)
    assert serial[4] == 2 * (PAIRS - 1)


def test_up_to_the_configured_number_of_calls_are_in_flight_together(tmp_path: Path) -> None:
    gate = threading.Event()
    lead = watched(answers_of(LEAD_VERDICTS), gate=gate)
    second = watched(answers_of(SECOND_VERDICTS))

    def open_the_gate_when_four_calls_are_in_flight() -> None:
        deadline = time.monotonic() + 5
        while lead.active < 4 and time.monotonic() < deadline:
            time.sleep(0.001)
        gate.set()

    opener = threading.Thread(target=open_the_gate_when_four_calls_are_in_flight)
    opener.start()
    run(tmp_path, lead, second, concurrency=4)
    opener.join(timeout=10)
    assert lead.peak == 4


def test_one_thread_keeps_the_calls_one_at_a_time(tmp_path: Path) -> None:
    lead = watched(answers_of(LEAD_VERDICTS), delay=lambda _text: 0.002)
    second = watched(answers_of(SECOND_VERDICTS), delay=lambda _text: 0.002)
    run(tmp_path, lead, second, concurrency=1)
    assert lead.peak == second.peak == 1


def test_the_total_spent_plus_everything_reserved_stays_under_the_cap_at_every_call(
    tmp_path: Path,
) -> None:
    budget = Budget(30.0, 0.0, 0.05, unit="USD")
    seen: list[float] = []

    def observe() -> None:
        seen.append(budget.spent + budget.reserved)

    lead = watched(answers_of(LEAD_VERDICTS), delay=reversed_delay, observe=observe)
    second = watched(answers_of(SECOND_VERDICTS), delay=reversed_delay, observe=observe)
    run(tmp_path, lead, second, concurrency=8, options=Options(budget=budget))
    assert len(seen) == 2 * (PAIRS - 1)
    assert max(seen) < budget.limit
    assert budget.reserved == 0


def test_a_cap_that_allows_k_calls_lets_k_calls_start_and_every_one_reaches_the_ledger(
    tmp_path: Path,
) -> None:
    allowed = 5
    budget = Budget(0.26, 0.0, 0.05, unit="USD")
    gate = threading.Event()
    lead = watched(answers_of(LEAD_VERDICTS), cost=0.05, gate=gate)
    second = watched(answers_of(SECOND_VERDICTS), cost=0.05, gate=gate)

    def open_the_gate_when_the_cap_is_full() -> None:
        deadline = time.monotonic() + 5
        while not (budget.halted and lead.started + second.started == allowed):
            if time.monotonic() > deadline:
                break
            time.sleep(0.001)
        gate.set()

    opener = threading.Thread(target=open_the_gate_when_the_cap_is_full)
    opener.start()
    with pytest.raises(BudgetExceededError):
        run(tmp_path, lead, second, concurrency=8, options=Options(budget=budget))
    opener.join(timeout=10)
    assert lead.started + second.started == allowed
    assert lead.completed + second.completed == allowed
    assert len(ledger(tmp_path)) == allowed
    assert sum(call.cost for call in ledger(tmp_path)) == pytest.approx(0.25)
    assert budget.spent < budget.limit
    assert not (tmp_path / "out").exists()


def test_a_run_stopped_by_the_unanswered_limit_keeps_every_call_in_flight_in_the_ledger(
    tmp_path: Path,
) -> None:
    lead = Watched(
        two_step_backend(
            lambda *_: 0.9,
            answers=answers_of(LEAD_VERDICTS),
            failing=dict.fromkeys(TEXTS.values(), "garbled"),
        ),
        delay=lambda _text: 0.02,
        cost=0.01,
    )
    second = watched(answers_of(SECOND_VERDICTS), delay=lambda _text: 0.02, cost=0.01)
    with pytest.raises(InvalidStreakError):
        run(tmp_path, lead, second, concurrency=2, options=Options(limits=UnansweredLimits(2, 1.0)))
    assert lead.active == second.active == 0
    assert len(ledger(tmp_path)) == lead.completed + second.completed
    assert not (tmp_path / "out").exists()
    asked = {target_of(request) for request in lead.requests}
    assert {"<t00>", "<t01>"} <= asked
    assert asked <= {"<t00>", "<t01>", "<t02>", "<t03>"}
    assert {target_of(request) for request in second.requests} <= asked


def test_a_failure_that_stops_the_run_starts_no_new_call_and_keeps_those_in_flight(
    tmp_path: Path,
) -> None:
    lead = watched(answers_of(LEAD_VERDICTS), delay=lambda _text: 0.02)
    second = watched(
        answers_of(SECOND_VERDICTS),
        delay=lambda _text: 0.02,
        fail_with=JudgeUnavailableError("no credit"),
        fail_after=2,
    )
    with pytest.raises(JudgeUnavailableError, match="no credit"):
        run(tmp_path, lead, second, concurrency=4)
    assert lead.active == second.active == 0
    first_eight = {f"<t{number:02d}>" for number in (0, 1, 2, 3, 4, 6, 7, 8)}
    assert {target_of(request) for request in lead.requests} <= first_eight
    assert {target_of(request) for request in second.requests} <= first_eight
    assert len(ledger(tmp_path)) == lead.completed + second.completed
    assert not (tmp_path / "out").exists()


def test_a_lost_key_halts_the_budget_so_no_later_attempt_of_a_pair_in_flight_starts(
    tmp_path: Path,
) -> None:
    budget = Budget(30.0, 0.0, 0.05, unit="USD")
    gate = threading.Event()
    lost = JudgeUnavailableError("no credit")
    lead = watched(
        answers_of(LEAD_VERDICTS),
        gate=gate,
        gate_text="<t00>",
        fail_with=lost,
        fail_text="<t01>",
    )
    second = watched(answers_of(SECOND_VERDICTS))

    def open_the_gate_once_the_key_is_lost() -> None:
        deadline = time.monotonic() + 5
        while not budget.halted and time.monotonic() < deadline:
            time.sleep(0.001)
        gate.set()

    opener = threading.Thread(target=open_the_gate_once_the_key_is_lost)
    opener.start()
    with pytest.raises(JudgeUnavailableError) as raised:
        run(tmp_path, lead, second, concurrency=2, options=Options(budget=budget))
    opener.join(timeout=10)
    assert raised.value is lost
    assert {target_of(request) for request in lead.requests} <= {"<t00>"}
    assert lead.started == 2
    assert second.started == 0
    assert len(ledger(tmp_path)) == lead.completed + second.completed
    assert not (tmp_path / "out").exists()


def test_a_second_run_is_served_by_the_ledger_whatever_the_concurrency(tmp_path: Path) -> None:
    run(tmp_path, watched(answers_of(LEAD_VERDICTS)), watched(answers_of(SECOND_VERDICTS)), 1)
    lead = watched(answers_of(LEAD_VERDICTS))
    second = watched(answers_of(SECOND_VERDICTS))
    report = run(tmp_path, lead, second, concurrency=8)
    assert lead.started == second.started == 0
    assert report.cost_usd_this_run == 0
    lines = ledger(tmp_path)
    assert len(lines) == 2 * (PAIRS - 1)
    assert json.loads((tmp_path / "out" / "stepb_labelling_metrics.json").read_text("utf-8"))
