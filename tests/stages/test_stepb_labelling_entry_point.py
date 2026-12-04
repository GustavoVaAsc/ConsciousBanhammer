import ast
import inspect
import json
import logging
from contextlib import closing
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import yaml

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.core.settings import StageParams
from banhammer.labeling import (
    OPENROUTER_API_KEY_VARIABLE,
    STEPB_CALLS_FILE_NAME,
    BudgetExceededError,
    CallCache,
    HostedCandidateError,
    HostedLabellingNotApprovedError,
    HostedModelSettings,
    JudgeClient,
    JudgeStopRunError,
    JudgeUnavailableError,
    LedgerExistsError,
    LedgerMissingError,
    OpenRouterSettings,
    Stage1HitsError,
    StepAIncompleteError,
    StepBLabellingStore,
)
from banhammer.stages import labeling_stage1, labeling_stepb
from dev_workspace import MESSAGE_IDS, REPO_ROOT, build_workspace, create_ledger, message_number
from judge_double import FakeJudgeBackend
from stage1_double import target_of, two_step_backend, verdict_answer

OPENROUTER_KEY = "sk-or-v1-" + "o" * 40  # pragma: allowlist secret
LEAD = "google/gemma-4-31b-it"
SECOND = "qwen/qwen4-35b-a3b"
TEXT = {n: f"<text {MESSAGE_IDS[n]}>" for n in range(8)}
LEAD_ANSWERS = {
    TEXT[1]: verdict_answer("V1", 1, ["alpha-01"]),
    TEXT[3]: verdict_answer("V0", 0, []),
    TEXT[5]: verdict_answer("V2", 2, ["alpha-02"]),
    TEXT[7]: verdict_answer("V1", 1, ["alpha-03"]),
}
SECOND_ANSWERS = {
    TEXT[1]: verdict_answer("V1", 2, ["alpha-01"]),
    TEXT[3]: verdict_answer("V1", 1, ["alpha-02"]),
    TEXT[5]: verdict_answer("V3", 3, ["alpha-01"]),
    TEXT[7]: verdict_answer("V1", 1, ["alpha-03"]),
}
HIT_TEXTS = set(LEAD_ANSWERS)
CALL_COST = 0.04


def step_a_p_yes(target: str, _rule_id: str) -> float:
    return 0.95 if message_number(target) % 2 else 0.05


def edit_params(workspace: Path, **sections: dict[str, Any]) -> None:
    path = workspace / PARAMS_FILE_NAME
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    for name, values in sections.items():
        document[name] |= values
    path.write_text(yaml.safe_dump(document), encoding="utf-8")


class Hosted:
    """The two hosted backends of a run, by model id, and the pins each was built with."""

    def __init__(
        self,
        answers: dict[str, dict[str, str]],
        failing: dict[str, dict[str, Any]] | None = None,
        cost: float = CALL_COST,
    ) -> None:
        broken = failing or {}
        self.backends = {
            model: two_step_backend(step_a_p_yes, answers=answered, failing=broken.get(model))
            for model, answered in answers.items()
        }
        for backend in self.backends.values():
            backend.cost = cost
        self.built: list[tuple[str | None, HostedModelSettings]] = []

    def build(
        self, _settings: OpenRouterSettings, api_key: str | None, model: HostedModelSettings
    ) -> FakeJudgeBackend:
        self.built.append((api_key, model))
        return self.backends[model.model]

    @property
    def requests(self) -> int:
        return sum(len(backend.requests) for backend in self.backends.values())


def use_hosted(monkeypatch: pytest.MonkeyPatch, hosted: Hosted) -> Hosted:
    monkeypatch.setattr(labeling_stepb, "OpenRouterJudgeBackend", hosted.build)
    return hosted


def two_models(cost: float = CALL_COST, **failing: dict[str, Any]) -> Hosted:
    return Hosted({LEAD: LEAD_ANSWERS, SECOND: SECOND_ANSWERS}, failing or None, cost)


@pytest.fixture
def workspace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    root = build_workspace(monkeypatch, tmp_path)
    edit_params(
        root,
        stepb_labelling={
            "output_dir": "stepb_labels",
            "pair_limit": None,
            "lead_model": LEAD,
            "second_model": SECOND,
            "agreed_sample_size": 5,
            "send_pairs_to_openrouter": True,
        },
    )
    monkeypatch.setenv(OPENROUTER_API_KEY_VARIABLE, OPENROUTER_KEY)
    create_ledger(root)
    return root


def run_stage_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        labeling_stage1, "VllmJudgeBackend", lambda *_a: two_step_backend(step_a_p_yes)
    )
    labeling_stage1.main()


def read_metrics(workspace: Path) -> dict[str, Any]:
    path = workspace / "stepb_labels" / "stepb_labelling_metrics.json"
    metrics: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return metrics


def test_a_run_labels_the_pairs_with_a_hit_by_both_models_and_the_rest_are_passes(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    run_stage_one(monkeypatch)
    hosted = use_hosted(monkeypatch, two_models())
    labeling_stepb.main()
    assert [(key, model.model, model.provider) for key, model in hosted.built] == [
        (OPENROUTER_KEY, LEAD, "parasail/fp8"),
        (OPENROUTER_KEY, SECOND, "akashml/fp8"),
    ]
    for model, backend in hosted.backends.items():
        assert len(backend.requests) == 4, model
        assert {target_of(request) for request in backend.requests} == HIT_TEXTS
        assert {request.model for request in backend.requests} == {model}
    labels = StepBLabellingStore(workspace / "stepb_labels").read_labels()
    assert labels.height == 8
    assert labels["pair_id"].to_list() == sorted(labels["pair_id"].to_list())
    by_pair = {row["pair_id"]: row for row in labels.iter_rows(named=True)}
    cited = by_pair[f"alpha|{MESSAGE_IDS[5]}"]
    assert (cited["verdict"], cited["rule_ids"]) == ("V2", ["alpha-02"])
    assert (cited["second_verdict"], cited["agree"]) == ("V3", False)
    passed = by_pair[f"alpha|{MESSAGE_IDS[0]}"]
    assert (passed["verdict"], passed["second_verdict"], passed["hit_rule_ids"]) == ("V0", "V0", [])
    assert "<text" not in caplog.text
    assert OPENROUTER_KEY not in caplog.text


def test_the_metrics_and_the_spot_check_queue_are_ids_and_counts_only(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_stage_one(monkeypatch)
    use_hosted(monkeypatch, two_models())
    labeling_stepb.main()
    metrics = read_metrics(workspace)
    assert (metrics["pool_pairs"], metrics["pairs"], metrics["hit_pairs"]) == (8, 8, 4)
    assert (metrics["labelled_pairs"], metrics["unlabelled_pairs"]) == (8, 0)
    assert metrics["final_verdicts"] == {"V0": 5, "V1": 2, "V2": 1, "V3": 0}
    assert metrics["agreement"]["compared_pairs"] == 4
    assert metrics["agreement"]["agreed_pairs"] == 2
    assert metrics["agreement"]["fully_agreed_pairs"] == 1
    assert metrics["agreement"]["full_agreement_rate"] == 0.25
    assert metrics["cost_usd_this_run"] == pytest.approx(8 * CALL_COST)
    assert metrics["lead"]["model"] == LEAD and metrics["second"]["model"] == SECOND
    assert metrics["step_a_model"] == "Qwen/Qwen3.5-9B"
    queue = StepBLabellingStore(workspace / "stepb_labels").read_spot_check()
    assert [(item.group.value, item.rank) for item in queue] == [
        ("disagree", 1),
        ("disagree", 2),
        ("detail_differs", 3),
        ("agree", 4),
    ]
    assert [item.pair_id for item in queue[:2]] == [
        f"alpha|{MESSAGE_IDS[5]}",
        f"alpha|{MESSAGE_IDS[3]}",
    ]
    assert [item.pair_id for item in queue[2:]] == [
        f"alpha|{MESSAGE_IDS[1]}",
        f"alpha|{MESSAGE_IDS[7]}",
    ]
    assert metrics["spot_check_detail_differs"] == 1
    assert metrics["spot_check_unlabelled"] == 0
    for name in ("stepb_labelling_metrics.json", "stepb_spot_check.jsonl"):
        assert "<text" not in (workspace / "stepb_labels" / name).read_text(encoding="utf-8")


def test_step_a_is_never_run_and_stage_one_labels_that_are_incomplete_stop_the_run(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    edit_params(workspace, stage1={"pair_limit": 5})
    run_stage_one(monkeypatch)
    hosted = use_hosted(monkeypatch, two_models())
    with pytest.raises(StepAIncompleteError, match=r"3 of 8 pairs") as error:
        labeling_stepb.main()
    assert "<text" not in str(error.value)
    assert hosted.requests == 0
    assert hosted.built == []
    assert not (workspace / "stepb_labels").exists()
    assert not hasattr(labeling_stepb, "VllmJudgeBackend")


def test_stage_one_labels_made_with_another_prompt_are_refused_before_any_call(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_stage_one(monkeypatch)
    edit_params(workspace, stage1={"hit_variant": "evidence"})
    hosted = use_hosted(monkeypatch, two_models())
    with pytest.raises(Stage1HitsError, match="metrics record"):
        labeling_stepb.main()
    assert hosted.requests == 0
    assert not (workspace / "stepb_labels").exists()


def test_a_pair_the_lead_refuses_has_no_final_label_and_is_counted(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_stage_one(monkeypatch)
    edit_params(workspace, labeling={"max_invalid_share": 0.5})
    use_hosted(monkeypatch, two_models(**{LEAD: {TEXT[3]: "refused"}}))
    labeling_stepb.main()
    labels = StepBLabellingStore(workspace / "stepb_labels").read_labels()
    refused = labels.filter(pl.col("pair_id") == f"alpha|{MESSAGE_IDS[3]}").row(0, named=True)
    assert (refused["verdict"], refused["lead_failure"]) == (None, "refused")
    assert refused["second_verdict"] == "V1"
    metrics = read_metrics(workspace)
    assert (metrics["labelled_pairs"], metrics["unlabelled_pairs"]) == (7, 1)
    assert metrics["lead_run"]["unanswered"]["refused"] == 1
    assert metrics["second_run"]["unanswered"]["refused"] == 0
    queue = StepBLabellingStore(workspace / "stepb_labels").read_spot_check()
    assert [
        (item.pair_id, item.group.value) for item in queue if item.group.value == "unlabelled"
    ] == [(f"alpha|{MESSAGE_IDS[3]}", "unlabelled")]


def test_a_smoke_run_asks_only_the_pairs_of_its_limit(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_stage_one(monkeypatch)
    edit_params(workspace, stepb_labelling={"pair_limit": 2})
    hosted = use_hosted(monkeypatch, two_models())
    labeling_stepb.main()
    assert all(len(backend.requests) == 2 for backend in hosted.backends.values())
    labels = StepBLabellingStore(workspace / "stepb_labels").read_labels()
    assert labels.height == 2
    metrics = read_metrics(workspace)
    assert (metrics["pair_limit"], metrics["pairs"], metrics["pool_pairs"]) == (2, 2, 8)


def test_a_second_run_is_served_by_the_ledger_at_no_cost_and_needs_no_key(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_stage_one(monkeypatch)
    use_hosted(monkeypatch, two_models())
    labeling_stepb.main()
    first = StepBLabellingStore(workspace / "stepb_labels").read_labels()
    monkeypatch.delenv(OPENROUTER_API_KEY_VARIABLE)
    cold = use_hosted(monkeypatch, two_models())
    labeling_stepb.main()
    assert cold.requests == 0
    assert [key for key, _ in cold.built] == [None, None]
    metrics = read_metrics(workspace)
    assert metrics["cost_usd_this_run"] == 0
    assert metrics["cost_usd_total"] == pytest.approx(8 * CALL_COST)
    assert metrics["lead_run"]["answers_from_cache"] == 4
    assert StepBLabellingStore(workspace / "stepb_labels").read_labels().equals(first)


def test_the_dollar_cap_stops_the_run_and_nothing_is_written(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_stage_one(monkeypatch)
    edit_params(
        workspace,
        openrouter={"max_cost_usd": 3.0, "max_call_cost_usd": 0.5},
        stepb_labelling={"concurrency": 1},
    )
    hosted = use_hosted(monkeypatch, two_models(cost=0.4))
    with pytest.raises(BudgetExceededError):
        labeling_stepb.main()
    assert hosted.requests == 7
    assert not (workspace / "stepb_labels").exists()
    with closing(CallCache(workspace / "cache" / STEPB_CALLS_FILE_NAME)) as spent:
        assert spent.total_cost() == pytest.approx(2.8)


def test_the_dollar_cap_holds_with_calls_in_flight_and_every_paid_call_is_in_the_ledger(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_stage_one(monkeypatch)
    edit_params(
        workspace,
        openrouter={"max_cost_usd": 3.0, "max_call_cost_usd": 0.5},
        stepb_labelling={"concurrency": 8},
    )
    hosted = use_hosted(monkeypatch, two_models(cost=0.4))
    with pytest.raises(BudgetExceededError):
        labeling_stepb.main()
    assert hosted.requests <= 7
    assert not (workspace / "stepb_labels").exists()
    with closing(CallCache(workspace / "cache" / STEPB_CALLS_FILE_NAME)) as spent:
        assert spent.total_cost() == pytest.approx(0.4 * hosted.requests)
        assert spent.total_cost() < 3.0


def test_the_cap_counts_what_every_earlier_run_and_model_spent_in_the_one_ledger(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_stage_one(monkeypatch)
    use_hosted(monkeypatch, two_models(cost=0.4))
    labeling_stepb.main()
    edit_params(
        workspace,
        openrouter={"max_cost_usd": 4.0, "max_call_cost_usd": 0.5},
        stepb_labelling={"second_model": "qwen/qwen3.8-27b", "concurrency": 1},
    )
    other = use_hosted(
        monkeypatch,
        Hosted({LEAD: LEAD_ANSWERS, "qwen/qwen3.8-27b": SECOND_ANSWERS}, cost=0.4),
    )
    with pytest.raises(BudgetExceededError):
        labeling_stepb.main()
    assert other.requests == 1
    with closing(CallCache(workspace / "cache" / STEPB_CALLS_FILE_NAME)) as spent:
        assert spent.total_cost() == pytest.approx(3.6)


def test_a_missing_key_stops_a_run_that_needs_the_hosted_judge(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_stage_one(monkeypatch)
    monkeypatch.delenv(OPENROUTER_API_KEY_VARIABLE)
    with pytest.raises(JudgeUnavailableError, match=OPENROUTER_API_KEY_VARIABLE):
        labeling_stepb.main()
    assert not (workspace / "stepb_labels").exists()


def test_a_reply_that_stops_the_run_leaves_nothing_written(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_stage_one(monkeypatch)
    hosted = use_hosted(monkeypatch, two_models())
    real_complete = hosted.backends[SECOND].complete

    def another_provider(request: Any) -> Any:
        if target_of(request) == TEXT[5]:
            message = "reply from another provider"
            raise JudgeStopRunError(message, cost=0.05)
        return real_complete(request)

    monkeypatch.setattr(hosted.backends[SECOND], "complete", another_provider)
    with pytest.raises(JudgeStopRunError):
        labeling_stepb.main()
    assert not (workspace / "stepb_labels").exists()


def test_a_reply_that_costs_more_than_the_hold_is_recorded_and_stops_the_run(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_stage_one(monkeypatch)
    edit_params(workspace, stepb_labelling={"concurrency": 1})
    hosted = use_hosted(monkeypatch, two_models())
    real_complete = hosted.backends[SECOND].complete

    def over_the_cap(request: Any) -> Any:
        if target_of(request) == TEXT[5]:
            message = "a call cost more than the most one call may cost"
            raise JudgeStopRunError(message, cost=0.6)
        return real_complete(request)

    monkeypatch.setattr(hosted.backends[SECOND], "complete", over_the_cap)
    with pytest.raises(JudgeStopRunError):
        labeling_stepb.main()
    assert not (workspace / "stepb_labels").exists()
    with closing(CallCache(workspace / "cache" / STEPB_CALLS_FILE_NAME)) as spent:
        assert spent.total_cost() == pytest.approx(5 * CALL_COST + 0.6)
    assert target_of(hosted.backends[LEAD].requests[-1]) == TEXT[5]
    assert {target_of(request) for request in hosted.backends[SECOND].requests} == {
        TEXT[1],
        TEXT[3],
    }


def test_a_model_that_is_not_a_candidate_is_refused_before_anything_is_read(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    edit_params(workspace, stepb_labelling={"second_model": "someone/else"})
    hosted = use_hosted(monkeypatch, two_models())
    with pytest.raises(HostedCandidateError, match="someone/else"):
        labeling_stepb.main()
    assert hosted.built == []


def test_the_entry_point_reads_its_params_through_its_params_class_and_the_keys_exist() -> None:
    assert issubclass(labeling_stepb.Params, StageParams)
    document = yaml.safe_load((REPO_ROOT / PARAMS_FILE_NAME).read_text(encoding="utf-8"))
    for key in labeling_stepb.Params.read_keys():
        value: Any = document
        for part in key.split("."):
            value = value[part]
    tree = ast.parse(Path(inspect.getfile(labeling_stepb)).read_text(encoding="utf-8"))
    calls = [
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    assert calls.count("start_stage") == 1
    assert not {"open", "ParamsFile", "safe_load"} & set(calls)


def test_the_stage_is_in_the_pipeline_and_its_ledger_is_an_uncached_persisted_out() -> None:
    pipeline = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]
    stage = pipeline["labeling_stepb"]
    assert stage["cmd"] == "python -m banhammer.stages.labeling_stepb"
    ledger = {
        next(iter(out)): out[next(iter(out))] for out in stage["outs"] if isinstance(out, dict)
    }
    assert ledger["${labeling.cache_dir}/stepb_bakeoff_calls.jsonl"] == {
        "cache": False,
        "persist": True,
    }
    assert "${stage1.output_dir}/stage1_labels.parquet" in stage["deps"]
    assert stage["metrics"] == [
        {"${stepb_labelling.output_dir}/stepb_labelling_metrics.json": {"cache": False}}
    ]


def test_the_stage_does_nothing_until_the_owner_switches_the_sending_on(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_stage_one(monkeypatch)
    edit_params(workspace, stepb_labelling={"send_pairs_to_openrouter": False})
    hosted = use_hosted(monkeypatch, two_models())
    with pytest.raises(HostedLabellingNotApprovedError, match="send_pairs_to_openrouter"):
        labeling_stepb.main()
    assert hosted.built == [] and hosted.requests == 0
    assert not (workspace / "stepb_labels").exists()
    assert (workspace / "cache" / STEPB_CALLS_FILE_NAME).read_text(encoding="utf-8") == ""


def test_a_missing_ledger_stops_the_run_before_any_call_unless_a_new_one_is_asked_for_once(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_stage_one(monkeypatch)
    ledger = workspace / "cache" / STEPB_CALLS_FILE_NAME
    ledger.unlink()
    hosted = use_hosted(monkeypatch, two_models())
    with pytest.raises(LedgerMissingError, match="start_new_ledger"):
        labeling_stepb.main()
    assert hosted.requests == 0
    assert not (workspace / "stepb_labels").exists()
    assert not ledger.exists()
    edit_params(workspace, openrouter={"start_new_ledger": True})
    labeling_stepb.main()
    with pytest.raises(LedgerExistsError, match="false"):
        labeling_stepb.main()
    edit_params(workspace, openrouter={"start_new_ledger": False})
    use_hosted(monkeypatch, two_models())
    labeling_stepb.main()
    assert read_metrics(workspace)["cost_usd_this_run"] == 0


def test_stage_one_metrics_that_record_another_hit_threshold_are_refused(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_stage_one(monkeypatch)
    edit_params(workspace, stage1={"hit_threshold": 0.3})
    hosted = use_hosted(monkeypatch, two_models())
    with pytest.raises(Stage1HitsError, match=r"hit threshold 0\.1"):
        labeling_stepb.main()
    assert hosted.requests == 0
    assert not (workspace / "stepb_labels").exists()


def test_both_clients_and_the_panel_share_one_budget_object_and_its_dollars_are_reported(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_stage_one(monkeypatch)
    use_hosted(monkeypatch, two_models())
    budgets: list[Any] = []

    class RecordingClient(JudgeClient):
        def __init__(
            self, backend: Any, cache: Any, budget: Any, settings: Any, pacer: Any
        ) -> None:
            budgets.append(budget)
            super().__init__(backend, cache, budget, settings, pacer)

    monkeypatch.setattr(labeling_stepb, "JudgeClient", RecordingClient)
    labeling_stepb.main()
    assert len(budgets) == 2
    assert budgets[0] is budgets[1]
    metrics = read_metrics(workspace)
    assert metrics["cost_usd_total"] == budgets[0].spent == pytest.approx(8 * CALL_COST)
    assert metrics["cost_usd_this_run"] == budgets[0].spent_this_run


def test_the_output_directory_is_private(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_stage_one(monkeypatch)
    use_hosted(monkeypatch, two_models())
    labeling_stepb.main()
    assert (workspace / "stepb_labels").stat().st_mode & 0o777 == 0o700
