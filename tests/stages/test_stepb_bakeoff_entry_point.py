import ast
import inspect
import json
import logging
import re
import sys
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
import yaml

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.core.settings import StageParams
from banhammer.labeling import (
    HIT_BAKEOFF_CALLS_FILE_NAME,
    OPENROUTER_API_KEY_VARIABLE,
    STEPB_CALLS_FILE_NAME,
    BudgetExceededError,
    CacheMissError,
    CallCache,
    HostedModelSettings,
    InvalidStreakError,
    JudgeCompletion,
    JudgeRequest,
    JudgeUnavailableError,
    LedgerExistsError,
    LedgerMissingError,
    OpenRouterSettings,
    StepAIncompleteError,
    StepBJudge,
    StepBStage,
    VerdictLogprobError,
)
from banhammer.stages import labeling_hit_bakeoff, labeling_stepb_bakeoff
from dev_workspace import MESSAGE_IDS, REPO_ROOT, build_workspace, create_ledger, message_number
from judge_double import FakeJudgeBackend
from openrouter_double import HOSTED_MODEL, REVISION
from stage1_double import is_hit_request, target_of, two_step_backend, verdict_answer

OPENROUTER_KEY = "sk-or-v1-" + "o" * 40  # pragma: allowlist secret
CALL_COST = 0.004
TEXT_1, TEXT_3, TEXT_5 = (f"<text {MESSAGE_IDS[n]}>" for n in (1, 3, 5))
ANSWERS = {
    TEXT_1: verdict_answer("V1", 1, ["alpha-01"]),
    TEXT_3: verdict_answer("V0", 0, []),
    TEXT_5: verdict_answer("V2", 2, ["alpha-02"]),
}


class PricedBackend:
    """The hosted judge double: a two-step backend that charges `CALL_COST` dollars a call."""

    def __init__(self, inner: FakeJudgeBackend, cached: tuple[int | None, ...] = ()) -> None:
        self._inner = inner
        self._cached = cached
        self.closed = False

    @property
    def requests(self) -> list[JudgeRequest]:
        return self._inner.requests

    def close(self) -> None:
        self.closed = True

    def ensure_ready(self) -> None:
        self._inner.ensure_ready()

    def complete(self, request: JudgeRequest) -> JudgeCompletion:
        completion = self._inner.complete(request)
        index = len(self._inner.requests) - 1
        cached = self._cached[index] if index < len(self._cached) else None
        return completion.model_copy(update={"cost": CALL_COST, "cached_prompt_tokens": cached})


@pytest.fixture
def workspace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    root = build_workspace(monkeypatch, tmp_path)
    edit_params(root, stepb_bakeoff={"pair_limit": None, "candidate": HOSTED_MODEL})
    monkeypatch.setenv(OPENROUTER_API_KEY_VARIABLE, OPENROUTER_KEY)
    create_ledger(root)
    return root


def step_a_p_yes(target: str, _rule_id: str) -> float:
    return 0.95 if message_number(target) % 2 else 0.05


def warm_step_a(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        labeling_hit_bakeoff, "VllmJudgeBackend", lambda *_a: two_step_backend(step_a_p_yes)
    )
    labeling_hit_bakeoff.main()


def hosted_backend(
    monkeypatch: pytest.MonkeyPatch,
    failing: dict[str, Any] | None = None,
    cached: tuple[int | None, ...] = (),
) -> tuple[PricedBackend, list[tuple[str | None, HostedModelSettings]]]:
    backend = PricedBackend(
        two_step_backend(step_a_p_yes, answers=ANSWERS, failing=failing), cached
    )
    built: list[tuple[str | None, HostedModelSettings]] = []

    def build(
        _settings: OpenRouterSettings, api_key: str | None, model: HostedModelSettings
    ) -> PricedBackend:
        built.append((api_key, model))
        return backend

    monkeypatch.setattr(labeling_stepb_bakeoff, "OpenRouterJudgeBackend", build)
    return backend, built


def edit_params(workspace: Path, **sections: dict[str, Any]) -> None:
    path = workspace / PARAMS_FILE_NAME
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    for name, values in sections.items():
        document[name] |= values
    path.write_text(yaml.safe_dump(document), encoding="utf-8")


def read_report(workspace: Path, scope: str = "all") -> dict[str, Any]:
    (path,) = (workspace / "stepb").glob(
        f"stepb_bakeoff_qwen-qwen3.5-397b-a17b_parasail-fp8_*_{scope}.json"
    )
    report: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return report


def test_a_run_asks_the_hosted_judge_only_about_the_hit_pairs_and_scores_it(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    warm_step_a(monkeypatch)
    backend, built = hosted_backend(monkeypatch)
    labeling_stepb_bakeoff.main()
    assert [(key, model.model, model.provider) for key, model in built] == [
        (OPENROUTER_KEY, HOSTED_MODEL, "parasail/fp8")
    ]
    assert backend.closed
    assert len(backend.requests) == 3
    assert not any(is_hit_request(request) for request in backend.requests)
    assert {request.model for request in backend.requests} == {HOSTED_MODEL}
    assert {request.revision for request in backend.requests} == {REVISION}
    report = read_report(workspace)
    assert {request.prompt_version for request in backend.requests} == {report["prompt_version"]}
    assert (report["draw_pairs"], report["scanned_pairs"], report["hit_pairs"]) == (6, 6, 3)
    assert (report["evaluated_pairs"], report["step_b_pairs"]) == (6, 3)
    scores = report["scores"]
    assert (scores["answered_pairs"], scores["correct_pairs"]) == (6, 4)
    assert scores["accuracy"] == pytest.approx(4 / 6)
    assert scores["violation"] == {
        "true_positives": 2,
        "false_positives": 0,
        "false_negatives": 1,
        "true_negatives": 3,
        "precision": 1.0,
        "recall": pytest.approx(2 / 3),
    }
    assert scores["confusion"]["V0"] == {"V0": 3, "V1": 0, "V2": 0, "V3": 0}
    assert scores["confusion"]["V1"] == {"V0": 1, "V1": 1, "V2": 1, "V3": 0}
    assert scores["rule_agreement"] == {"pairs": 2, "primary_agree": 1, "any_agree": 1}
    assert scores["violations_without_hit"] == 0
    assert report["unanswered"]["refused"] == 0
    assert (report["answers_from_judge"], report["answers_from_cache"]) == (3, 0)
    assert report["cost_usd_this_run"] == pytest.approx(3 * CALL_COST)
    assert report["cost_usd_total"] == pytest.approx(3 * CALL_COST)
    assert report["prompt_cache"] == {
        "calls": 3,
        "prompt_tokens": 30,
        "cached_tokens": 0,
        "cached_share": None,
        "calls_without_figure": 3,
    }
    assert (report["model"], report["provider"], report["quantization"]) == (
        HOSTED_MODEL,
        "parasail/fp8",
        "fp8",
    )
    assert report["step_a_model"] == "Qwen/Qwen3.5-9B"
    assert report["hit_threshold"] == 0.1
    assert report["pair_limit"] is None
    assert "<text" not in caplog.text
    assert "<text" not in json.dumps(report)
    assert OPENROUTER_KEY not in json.dumps(report) + caplog.text


def test_step_a_is_never_run_and_a_missing_answer_in_its_cache_stops_the_run(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend, _ = hosted_backend(monkeypatch)
    with pytest.raises(CacheMissError, match=HIT_BAKEOFF_CALLS_FILE_NAME) as error:
        labeling_stepb_bakeoff.main()
    assert "labeling_hit_bakeoff" in str(error.value)
    assert backend.requests == []
    assert not (workspace / "stepb").exists()
    assert not hasattr(labeling_stepb_bakeoff, "VllmJudgeBackend")
    assert len(CallCache(workspace / "cache" / HIT_BAKEOFF_CALLS_FILE_NAME)) == 0


def test_a_step_a_cache_of_another_hit_variant_is_a_miss(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warm_step_a(monkeypatch)
    edit_params(workspace, stepb_bakeoff={"hit_variant": "evidence"})
    backend, _ = hosted_backend(monkeypatch)
    with pytest.raises(CacheMissError):
        labeling_stepb_bakeoff.main()
    assert backend.requests == []


def test_a_labelled_pair_without_a_readable_step_a_answer_fails_the_run_with_a_count(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warm_step_a(monkeypatch)
    backend, _ = hosted_backend(monkeypatch)
    real_hits = StepBJudge.hits

    def unreadable_for_one(self: StepBJudge, item: Any) -> Any:
        if item.message == TEXT_3:
            raise VerdictLogprobError("no logprobs")
        return real_hits(self, item)

    monkeypatch.setattr(StepBJudge, "hits", unreadable_for_one)
    with pytest.raises(StepAIncompleteError, match=r"1 of 6 labelled pairs") as error:
        labeling_stepb_bakeoff.main()
    assert "<text" not in str(error.value)
    assert backend.requests == []
    assert not (workspace / "stepb").exists()


def test_the_hosted_judge_is_asked_one_pair_at_a_time_because_the_cap_depends_on_it(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warm_step_a(monkeypatch)
    hosted_backend(monkeypatch)
    in_flight = 0
    most_in_flight = 0
    asked = 0
    real_verdict = StepBJudge.verdict

    def counted(self: StepBJudge, item: Any, hits: Any) -> Any:
        nonlocal in_flight, most_in_flight, asked
        in_flight += 1
        asked += 1
        most_in_flight = max(most_in_flight, in_flight)
        try:
            return real_verdict(self, item, hits)
        finally:
            in_flight -= 1

    monkeypatch.setattr(StepBJudge, "verdict", counted)
    labeling_stepb_bakeoff.main()
    assert (asked, most_in_flight) == (3, 1)
    source = inspect.getsource(sys.modules[StepBStage.__module__])
    assert not {"threading", "asyncio", "concurrent"} & set(
        re.findall(r"^(?:import|from) (\w+)", source, re.M)
    )


def test_the_report_sums_the_prompt_cache_and_counts_the_calls_that_gave_no_figure(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warm_step_a(monkeypatch)
    hosted_backend(monkeypatch, cached=(6, None, 4))
    labeling_stepb_bakeoff.main()
    assert read_report(workspace)["prompt_cache"] == {
        "calls": 3,
        "prompt_tokens": 30,
        "cached_tokens": 10,
        "cached_share": 0.5,
        "calls_without_figure": 1,
    }


def test_a_rerun_from_the_hosted_call_cache_reports_the_figures_of_the_paid_calls(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warm_step_a(monkeypatch)
    hosted_backend(monkeypatch, cached=(6, 6, 6))
    labeling_stepb_bakeoff.main()
    monkeypatch.delenv(OPENROUTER_API_KEY_VARIABLE)
    hosted_backend(monkeypatch)
    labeling_stepb_bakeoff.main()
    report = read_report(workspace)
    assert report["answers_from_cache"] == 3
    assert report["prompt_cache"]["cached_tokens"] == 18


def test_a_smoke_run_asks_only_the_pairs_of_its_limit_and_writes_its_own_report(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warm_step_a(monkeypatch)
    edit_params(workspace, stepb_bakeoff={"pair_limit": 2})
    backend, _ = hosted_backend(monkeypatch)
    labeling_stepb_bakeoff.main()
    assert len(backend.requests) == 2
    report = read_report(workspace, "first2")
    assert (report["pair_limit"], report["evaluated_pairs"], report["step_b_pairs"]) == (2, 2, 2)
    assert report["hit_pairs"] == 3
    assert report["cost_usd_this_run"] == pytest.approx(2 * CALL_COST)
    assert not list((workspace / "stepb").glob("*_all.json"))


def test_the_dollar_cap_stops_the_run_before_the_call_that_would_cross_it(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warm_step_a(monkeypatch)
    edit_params(workspace, openrouter={"max_cost_usd": 0.01, "max_call_cost_usd": CALL_COST})
    backend, _ = hosted_backend(monkeypatch)
    with pytest.raises(BudgetExceededError):
        labeling_stepb_bakeoff.main()
    assert len(backend.requests) == 2
    assert not (workspace / "stepb").exists()
    with closing(CallCache(workspace / "cache" / STEPB_CALLS_FILE_NAME)) as spent:
        assert spent.total_cost() == pytest.approx(2 * CALL_COST)
        assert spent.total_cost() <= 0.01


def test_the_cap_counts_what_every_earlier_run_and_model_spent(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warm_step_a(monkeypatch)
    hosted_backend(monkeypatch)
    labeling_stepb_bakeoff.main()
    edit_params(
        workspace,
        openrouter={"max_cost_usd": 0.02, "max_call_cost_usd": CALL_COST},
        stepb_bakeoff={"candidate": "qwen/qwen3.8-27b"},
    )
    other, _ = hosted_backend(monkeypatch)
    with pytest.raises(BudgetExceededError):
        labeling_stepb_bakeoff.main()
    assert len(other.requests) == 1
    with closing(CallCache(workspace / "cache" / STEPB_CALLS_FILE_NAME)) as spent:
        assert spent.total_cost() == pytest.approx(4 * CALL_COST)


def test_a_second_run_is_served_by_the_hosted_call_cache_at_no_cost_and_needs_no_key(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warm_step_a(monkeypatch)
    hosted_backend(monkeypatch)
    labeling_stepb_bakeoff.main()
    monkeypatch.delenv(OPENROUTER_API_KEY_VARIABLE)
    cold, built = hosted_backend(monkeypatch)
    labeling_stepb_bakeoff.main()
    assert cold.requests == []
    assert built[0][0] is None
    report = read_report(workspace)
    assert (report["answers_from_judge"], report["answers_from_cache"]) == (0, 3)
    assert report["cost_usd_this_run"] == 0
    assert report["cost_usd_total"] == pytest.approx(3 * CALL_COST)


def test_a_candidate_has_its_own_cache_keys_and_its_own_report(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warm_step_a(monkeypatch)
    hosted_backend(monkeypatch)
    labeling_stepb_bakeoff.main()
    edit_params(workspace, stepb_bakeoff={"candidate": "qwen/qwen3.8-27b"})
    other, built = hosted_backend(monkeypatch)
    labeling_stepb_bakeoff.main()
    assert len(other.requests) == 3
    assert {request.model for request in other.requests} == {"qwen/qwen3.8-27b"}
    assert built[0][1].provider == "near-ai/fp8"
    assert len(list((workspace / "stepb").glob("stepb_bakeoff_*_all.json"))) == 2


def test_pairs_the_hosted_judge_refuses_are_counted_and_left_out_of_the_scores(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warm_step_a(monkeypatch)
    edit_params(workspace, labeling={"max_invalid_share": 0.5})
    hosted_backend(monkeypatch, failing={TEXT_3: "refused"})
    labeling_stepb_bakeoff.main()
    report = read_report(workspace)
    assert report["unanswered"] == {
        "refused": 1,
        "truncated": 0,
        "logprob_error": 0,
        "citation_error": 0,
        "failed": 0,
        "violations": 1,
        "clean": 0,
    }
    assert report["scores"]["answered_pairs"] == 5
    failed = [result for result in report["results"] if result["failure"]]
    assert [result["verdict"] for result in failed] == [None]


def test_a_hosted_judge_that_fails_every_pair_in_a_row_stops_the_run(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warm_step_a(monkeypatch)
    edit_params(workspace, labeling={"max_consecutive_invalid": 2, "max_invalid_share": 1.0})
    hosted_backend(monkeypatch, failing={TEXT_1: "garbled", TEXT_3: "garbled", TEXT_5: "garbled"})
    with pytest.raises(InvalidStreakError):
        labeling_stepb_bakeoff.main()
    assert not (workspace / "stepb").exists()


def test_a_missing_key_stops_a_run_that_needs_the_hosted_judge(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warm_step_a(monkeypatch)
    monkeypatch.delenv(OPENROUTER_API_KEY_VARIABLE)
    with pytest.raises(JudgeUnavailableError, match=OPENROUTER_API_KEY_VARIABLE):
        labeling_stepb_bakeoff.main()
    assert not (workspace / "stepb").exists()


def test_the_hit_rules_reach_the_verdict_prompt_and_the_message_text_only_the_hosted_judge(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warm_step_a(monkeypatch)
    backend, _ = hosted_backend(monkeypatch)
    labeling_stepb_bakeoff.main()
    targets = {target_of(request) for request in backend.requests}
    assert targets == {TEXT_1, TEXT_3, TEXT_5}


def test_the_entry_point_reads_its_params_through_its_params_class_and_the_keys_exist() -> None:
    assert issubclass(labeling_stepb_bakeoff.Params, StageParams)
    document = yaml.safe_load((REPO_ROOT / PARAMS_FILE_NAME).read_text(encoding="utf-8"))
    for key in labeling_stepb_bakeoff.Params.read_keys():
        value: Any = document
        for part in key.split("."):
            value = value[part]
    tree = ast.parse(Path(inspect.getfile(labeling_stepb_bakeoff)).read_text(encoding="utf-8"))
    calls = [
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    assert calls.count("start_stage") == 1
    assert not {"open", "ParamsFile", "safe_load"} & set(calls)


def test_the_stage_is_not_in_the_pipeline_because_a_rerun_would_spend_money() -> None:
    pipeline = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]
    assert "labeling_stepb_bakeoff" not in pipeline


def test_a_missing_ledger_stops_the_run_unless_the_owner_starts_a_new_one_once(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warm_step_a(monkeypatch)
    ledger = workspace / "cache" / STEPB_CALLS_FILE_NAME
    ledger.unlink()
    backend, _ = hosted_backend(monkeypatch)
    with pytest.raises(LedgerMissingError, match="start_new_ledger"):
        labeling_stepb_bakeoff.main()
    assert backend.requests == []
    assert not ledger.exists()
    edit_params(workspace, openrouter={"start_new_ledger": True})
    labeling_stepb_bakeoff.main()
    assert ledger.exists()
    with pytest.raises(LedgerExistsError, match="false"):
        labeling_stepb_bakeoff.main()
    edit_params(workspace, openrouter={"start_new_ledger": False})
    hosted_backend(monkeypatch)
    labeling_stepb_bakeoff.main()
