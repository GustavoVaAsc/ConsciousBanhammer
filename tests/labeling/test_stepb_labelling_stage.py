import json
import logging
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from banhammer.core.constants import Verdict
from banhammer.labeling import (
    Budget,
    BudgetExceededError,
    CallCache,
    InvalidShareError,
    InvalidStreakError,
    PairScope,
    SpotCheckGroup,
    SpotCheckQueue,
    StepBLabellingReport,
    StepBLabellingStage,
    StepBLabellingStore,
    UnansweredLimits,
)
from banhammer.messages import MessageSchemaError
from judge_double import FakeJudgeBackend
from stage1_double import two_step_backend, verdict_answer
from stepb_double import (
    Failing,
    items_frame,
    panel_for,
    provenance,
    stage1_hits,
)

TEXTS = {f"alpha|m{n}": f"<t{n}>" for n in range(1, 5)}
HITS = {
    "alpha|m1": ["alpha-01"],
    "alpha|m2": ["alpha-01", "alpha-02"],
    "alpha|m3": [],
    "alpha|m4": ["alpha-01"],
}
LEAD_ANSWERS = {
    "<t1>": verdict_answer("V1", 1, ["alpha-01"]),
    "<t2>": verdict_answer("V1", 1, ["alpha-01"]),
    "<t4>": verdict_answer("V3", 3, ["alpha-01"]),
}
SECOND_ANSWERS = {
    "<t1>": verdict_answer("V1", 1, ["alpha-01"]),
    "<t2>": verdict_answer("V3", 2, ["alpha-02"]),
    "<t4>": verdict_answer("V2", 1, ["alpha-01"]),
}
LIMITS = UnansweredLimits(10, 0.9)


def backend(answers: dict[str, str], failing: Failing | None = None) -> FakeJudgeBackend:
    return two_step_backend(lambda *_: 0.9, answers=answers, failing=failing)


@dataclass(frozen=True)
class Options:
    sample: int = 5
    limits: UnansweredLimits = LIMITS
    budget: Budget | None = None
    hits: dict[str, list[str] | None] | None = None


def run_stage(
    tmp_path: Path, lead: FakeJudgeBackend, second: FakeJudgeBackend, options: Options = Options()
) -> StepBLabellingReport:
    panel, cache = panel_for(tmp_path, lead, second, options.budget)
    stage = StepBLabellingStage(
        panel,
        SpotCheckQueue(options.sample, np.random.default_rng(0)),
        StepBLabellingStore(tmp_path / "out"),
        provenance(),
        options.limits,
    )
    stage1 = stage1_hits(options.hits or HITS)
    items = items_frame(TEXTS)
    try:
        scoped = PairScope(None, np.random.default_rng(0)).select(items, stage1)
        return stage.run(scoped, items.height)
    finally:
        cache.close()


def test_a_run_labels_every_pair_and_writes_labels_queue_and_metrics(tmp_path: Path) -> None:
    lead = backend(LEAD_ANSWERS, {"<t4>": "refused"})
    second = backend(SECOND_ANSWERS)
    report = run_stage(tmp_path, lead, second)
    store = StepBLabellingStore(tmp_path / "out")
    labels = store.read_labels()
    assert labels["pair_id"].to_list() == list(TEXTS)
    assert labels["verdict"].to_list() == ["V1", "V1", "V0", None]
    assert labels["second_verdict"].to_list() == ["V1", "V3", "V0", "V2"]
    assert labels["agree"].to_list() == [True, False, True, None]
    assert labels["lead_failure"].to_list() == [None, None, None, "refused"]
    assert labels["rule_ids"].to_list() == [["alpha-01"], ["alpha-01"], [], None]
    assert [(item.pair_id, item.group, item.rank) for item in store.read_spot_check()] == [
        ("alpha|m2", SpotCheckGroup.DISAGREE, 1),
        ("alpha|m4", SpotCheckGroup.UNLABELLED, 2),
        ("alpha|m1", SpotCheckGroup.AGREE, 3),
    ]
    assert store.read_metrics() == report


def test_the_metrics_count_pairs_verdicts_agreement_failures_and_dollars(tmp_path: Path) -> None:
    report = run_stage(
        tmp_path, backend(LEAD_ANSWERS, {"<t4>": "refused"}), backend(SECOND_ANSWERS)
    )
    assert (report.pool_pairs, report.pairs, report.hit_pairs, report.no_hit_pairs) == (4, 4, 3, 1)
    assert (report.labelled_pairs, report.unlabelled_pairs) == (3, 1)
    assert report.final_verdicts == {Verdict.V0: 1, Verdict.V1: 2, Verdict.V2: 0, Verdict.V3: 0}
    assert (report.agreement.compared_pairs, report.agreement.agreed_pairs) == (2, 1)
    assert report.agreement.agreement_rate == 0.5
    assert report.agreement.disagreements_by_gap == {1: 0, 2: 1, 3: 0}
    assert report.lead_run.unanswered["refused"] == 1
    assert sum(report.second_run.unanswered.values()) == 0
    assert report.second_run.verdicts == {
        Verdict.V0: 0,
        Verdict.V1: 1,
        Verdict.V2: 1,
        Verdict.V3: 1,
    }
    assert (report.lead_run.answers_from_judge, report.second_run.answers_from_judge) == (2, 3)
    assert report.cost_usd_this_run == pytest.approx(5.0)
    assert report.cost_usd_total == pytest.approx(5.0)
    queued = (
        report.spot_check_disagreements,
        report.spot_check_detail_differs,
        report.spot_check_unlabelled,
        report.spot_check_agreed,
    )
    assert queued == (1, 0, 1, 1)
    assert (report.agreement.fully_agreed_pairs, report.agreement.full_agreement_rate) == (1, 0.5)
    assert report.pair_limit is None
    assert (report.lead.model, report.second.model) == (
        "google/gemma-4-31b-it",
        "qwen/qwen4-35b-a3b",
    )


def test_a_pair_with_the_same_verdict_and_another_severity_is_queued_after_the_disagreements(
    tmp_path: Path,
) -> None:
    other_severity = SECOND_ANSWERS | {"<t1>": verdict_answer("V1", 2, ["alpha-01"])}
    report = run_stage(tmp_path, backend(LEAD_ANSWERS), backend(other_severity))
    queue = StepBLabellingStore(tmp_path / "out").read_spot_check()
    assert [(item.pair_id, item.group) for item in queue] == [
        ("alpha|m2", SpotCheckGroup.DISAGREE),
        ("alpha|m4", SpotCheckGroup.DISAGREE),
        ("alpha|m1", SpotCheckGroup.DETAIL_DIFFERS),
    ]
    assert (report.agreement.agreed_pairs, report.agreement.fully_agreed_pairs) == (1, 0)
    assert report.spot_check_detail_differs == 1


def test_only_the_pairs_with_a_hit_are_asked_and_both_models_are_asked_about_each(
    tmp_path: Path,
) -> None:
    lead, second = backend(LEAD_ANSWERS), backend(SECOND_ANSWERS)
    run_stage(tmp_path, lead, second)
    assert len(lead.requests) == len(second.requests) == 3
    assert {request.model for request in lead.requests} == {"google/gemma-4-31b-it"}
    assert {request.model for request in second.requests} == {"qwen/qwen4-35b-a3b"}


def test_a_pair_the_lead_failed_has_no_final_label_and_is_never_a_silent_pass(
    tmp_path: Path,
) -> None:
    run_stage(tmp_path, backend(LEAD_ANSWERS, {"<t4>": "garbled"}), backend(SECOND_ANSWERS))
    labels = StepBLabellingStore(tmp_path / "out").read_labels()
    failed = labels.filter(labels["pair_id"] == "alpha|m4").row(0, named=True)
    assert (failed["verdict"], failed["severity"], failed["rule_ids"]) == (None, None, None)
    assert failed["lead_failure"] == "failed"
    assert failed["agree"] is None
    assert failed["second_verdict"] == "V2"


def test_a_second_opinion_that_failed_is_marked_and_the_lead_label_stands(tmp_path: Path) -> None:
    run_stage(tmp_path, backend(LEAD_ANSWERS), backend(SECOND_ANSWERS, {"<t4>": "truncated"}))
    labels = StepBLabellingStore(tmp_path / "out").read_labels()
    failed = labels.filter(labels["pair_id"] == "alpha|m4").row(0, named=True)
    assert (failed["verdict"], failed["second_verdict"]) == ("V3", None)
    assert failed["second_failure"] == "truncated"
    assert failed["agree"] is None


def test_a_second_run_is_served_by_the_ledger_at_no_cost(tmp_path: Path) -> None:
    run_stage(tmp_path, backend(LEAD_ANSWERS), backend(SECOND_ANSWERS))
    lead, second = backend(LEAD_ANSWERS), backend(SECOND_ANSWERS)
    report = run_stage(tmp_path, lead, second)
    assert lead.requests == [] and second.requests == []
    assert report.cost_usd_this_run == 0
    assert report.cost_usd_total == pytest.approx(6.0)
    assert (report.lead_run.answers_from_cache, report.second_run.answers_from_cache) == (3, 3)
    assert (report.lead_run.answers_from_judge, report.second_run.answers_from_judge) == (0, 0)


def test_the_dollar_cap_stops_the_run_and_nothing_is_written(tmp_path: Path) -> None:
    lead, second = backend(LEAD_ANSWERS), backend(SECOND_ANSWERS)
    budget = Budget(3.0, 0.0, 0.5, unit="USD")
    with pytest.raises(BudgetExceededError):
        run_stage(tmp_path, lead, second, Options(budget=budget))
    assert not (tmp_path / "out").exists()
    with closing(CallCache(tmp_path / "ledger.jsonl")) as spent:
        assert spent.total_cost() == pytest.approx(3.0)
    assert len(lead.requests) + len(second.requests) == 3


def test_a_lead_that_fails_every_pair_in_a_row_stops_the_run_and_nothing_is_written(
    tmp_path: Path,
) -> None:
    failing: Failing = {"<t1>": "garbled", "<t2>": "garbled", "<t4>": "garbled"}
    with pytest.raises(InvalidStreakError):
        run_stage(
            tmp_path,
            backend(LEAD_ANSWERS, failing),
            backend(SECOND_ANSWERS),
            Options(limits=UnansweredLimits(2, 1.0)),
        )
    assert not (tmp_path / "out").exists()


def test_a_second_opinion_that_fails_too_many_pairs_stops_the_run_as_well(tmp_path: Path) -> None:
    failing: Failing = {"<t1>": "refused", "<t2>": "refused"}
    with pytest.raises(InvalidShareError):
        run_stage(
            tmp_path,
            backend(LEAD_ANSWERS),
            backend(SECOND_ANSWERS, failing),
            Options(limits=UnansweredLimits(10, 0.5)),
        )
    assert not (tmp_path / "out").exists()


def test_a_run_with_no_pair_to_ask_labels_the_passes_and_writes_empty_queue(
    tmp_path: Path,
) -> None:
    hits: dict[str, list[str] | None] = {pair_id: [] for pair_id in TEXTS}
    lead, second = backend(LEAD_ANSWERS), backend(SECOND_ANSWERS)
    report = run_stage(tmp_path, lead, second, Options(hits=hits))
    assert lead.requests == [] and second.requests == []
    assert (report.hit_pairs, report.labelled_pairs, report.cost_usd_this_run) == (0, 4, 0)
    assert report.agreement.agreement_rate is None
    assert StepBLabellingStore(tmp_path / "out").read_spot_check() == ()


def test_the_logs_and_the_files_hold_ids_and_counts_never_message_text(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    run_stage(tmp_path, backend(LEAD_ANSWERS), backend(SECOND_ANSWERS))
    assert "<t" not in caplog.text
    for path in (tmp_path / "out").iterdir():
        if path.suffix in {".json", ".jsonl"}:
            assert "<t" not in path.read_text(encoding="utf-8")
    assert json.loads((tmp_path / "out" / "stepb_labelling_metrics.json").read_text("utf-8"))


def test_labels_that_break_the_schema_stop_the_run_before_anything_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(self: StepBLabellingStore, labels: object) -> Path:
        raise MessageSchemaError("broken")

    monkeypatch.setattr(StepBLabellingStore, "write_labels", broken)
    with pytest.raises(MessageSchemaError):
        run_stage(tmp_path, backend(LEAD_ANSWERS), backend(SECOND_ANSWERS))
    assert not (tmp_path / "out").exists()
