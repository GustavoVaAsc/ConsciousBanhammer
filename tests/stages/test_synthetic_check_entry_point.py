import logging
from pathlib import Path
from typing import Any

import pytest
import yaml

from banhammer.core.constants import PARAMS_FILE_NAME, Verdict
from banhammer.labeling import (
    HIT_HARD_NEGATIVES,
    OPENROUTER_API_KEY_VARIABLE,
    VERDICT_EXAMPLES_FILE_NAME,
    FewShotExamples,
    HostedLabellingNotApprovedError,
    HostedModelSettings,
    JudgeModelSettings,
    LedgerMissingError,
    OpenRouterSettings,
    PromptSettings,
    SyntheticExampleError,
    SyntheticStore,
    TwoStepPrompt,
)
from banhammer.rules import RulesStore
from banhammer.stages import labeling_synthetic_check
from dev_workspace import REPO_ROOT, build_workspace, create_ledger
from judge_double import FakeJudgeBackend
from stage1_double import two_step_backend
from synthetic_double import answer_json, example, write_examples

OPENROUTER_KEY = "sk-or-v1-" + "o" * 40  # pragma: allowlist secret
LEAD = "google/gemma-4-31b-it"
SECOND = "qwen/qwen4-35b-a3b"
EXAMPLES = [
    example("b01-001", message="<s1>", parent="<p1>"),
    example("b01-002", message="<s2>", verdict=Verdict.V3, severity=3),
    example("b01-003", message="<s3>"),
]
LEAD_ANSWERS = {
    "<s1>": answer_json("V2", 2, ["alpha-01"]),
    "<s2>": answer_json("V3", 3, ["alpha-01"]),
    "<s3>": answer_json("V2", 2, ["alpha-01"]),
}
SECOND_ANSWERS = LEAD_ANSWERS | {"<s3>": answer_json("V3", 3, ["alpha-01"])}
CALL_COST = 0.04


def edit_params(workspace: Path, **sections: dict[str, Any]) -> None:
    path = workspace / PARAMS_FILE_NAME
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    for name, values in sections.items():
        document[name] |= values
    path.write_text(yaml.safe_dump(document), encoding="utf-8")


class Hosted:
    def __init__(self) -> None:
        self.backends = {
            model: two_step_backend(lambda *_: 0.9, answers=answers)
            for model, answers in ((LEAD, LEAD_ANSWERS), (SECOND, SECOND_ANSWERS))
        }
        for backend in self.backends.values():
            backend.cost = CALL_COST
        self.built: list[tuple[str | None, HostedModelSettings]] = []

    def build(
        self, _settings: OpenRouterSettings, api_key: str | None, model: HostedModelSettings
    ) -> FakeJudgeBackend:
        self.built.append((api_key, model))
        return self.backends[model.model]

    @property
    def requests(self) -> int:
        return sum(len(backend.requests) for backend in self.backends.values())


def use_hosted(monkeypatch: pytest.MonkeyPatch) -> Hosted:
    hosted = Hosted()
    monkeypatch.setattr(labeling_synthetic_check, "OpenRouterJudgeBackend", hosted.build)
    return hosted


@pytest.fixture
def workspace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    root = build_workspace(monkeypatch, tmp_path)
    edit_params(
        root,
        synthetic_check={
            "input_dir": "synthetic_in",
            "output_dir": "synthetic_out",
            "lead_model": LEAD,
            "second_model": SECOND,
            "send_pairs_to_openrouter": True,
        },
    )
    write_examples(root / "synthetic_in", EXAMPLES)
    monkeypatch.setenv(OPENROUTER_API_KEY_VARIABLE, OPENROUTER_KEY)
    create_ledger(root)
    return root


def test_a_run_keeps_the_examples_both_models_confirm(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    hosted = use_hosted(monkeypatch)
    labeling_synthetic_check.main()
    assert [(key, model.model, model.provider) for key, model in hosted.built] == [
        (OPENROUTER_KEY, LEAD, "parasail/fp8"),
        (OPENROUTER_KEY, SECOND, "akashml/fp8"),
    ]
    assert hosted.requests == 2 * len(EXAMPLES)
    store = SyntheticStore(workspace / "synthetic_out")
    assert [item.example_id for item in store.read_kept()] == ["b01-001", "b01-002"]
    assert [item.example_id for item in store.read_dropped()] == ["b01-003"]
    metrics = store.read_metrics()
    assert (metrics.overall.examples, metrics.overall.kept, metrics.overall.dropped) == (3, 2, 1)
    assert metrics.cost_usd_this_run == pytest.approx(2 * len(EXAMPLES) * CALL_COST)
    assert "<s" not in caplog.text
    assert OPENROUTER_KEY not in caplog.text


def test_the_switch_off_sends_nothing_and_reads_nothing(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    edit_params(workspace, synthetic_check={"send_pairs_to_openrouter": False})
    hosted = use_hosted(monkeypatch)
    with pytest.raises(HostedLabellingNotApprovedError):
        labeling_synthetic_check.main()
    assert hosted.built == [] and hosted.requests == 0
    assert not (workspace / "synthetic_out").exists()


def test_a_missing_ledger_stops_the_run_before_any_call(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (workspace / "cache" / "stepb_bakeoff_calls.jsonl").unlink()
    hosted = use_hosted(monkeypatch)
    with pytest.raises(LedgerMissingError):
        labeling_synthetic_check.main()
    assert hosted.requests == 0
    assert not (workspace / "synthetic_out").exists()


def test_a_missing_input_file_stops_the_run_before_any_call(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (workspace / "synthetic_in" / "synthetic_examples.jsonl").unlink()
    hosted = use_hosted(monkeypatch)
    with pytest.raises(SyntheticExampleError, match="does not exist"):
        labeling_synthetic_check.main()
    assert hosted.requests == 0


def test_a_rerun_is_served_by_the_ledger_and_costs_nothing(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_hosted(monkeypatch)
    labeling_synthetic_check.main()
    hosted = use_hosted(monkeypatch)
    labeling_synthetic_check.main()
    assert hosted.requests == 0
    metrics = SyntheticStore(workspace / "synthetic_out").read_metrics()
    assert metrics.cost_usd_this_run == 0
    assert metrics.cost_usd_total == pytest.approx(2 * len(EXAMPLES) * CALL_COST)


def test_the_stage_reads_only_the_keys_it_declares() -> None:
    assert labeling_synthetic_check.Params.read_keys() == {
        "core.seed",
        "labeling.cache_dir",
        "labeling.max_consecutive_invalid",
        "labeling.max_invalid_share",
        "openrouter.base_url",
        "openrouter.max_attempts",
        "openrouter.max_call_cost_usd",
        "openrouter.max_cost_usd",
        "openrouter.retry_after_max",
        "openrouter.retry_delay",
        "openrouter.retry_max_delay",
        "openrouter.start_new_ledger",
        "openrouter.timeout",
        "policy.crisis_rule_ids",
        "rules.output_dir",
        "stage1.allow_placeholder_examples",
        "stage1.hit_variant",
        "stage1.parent_max_characters",
        "stage1.prompts_dir",
        "stepb_bakeoff.candidates",
        "synthetic_check.concurrency",
        "synthetic_check.example_limit",
        "synthetic_check.input_dir",
        "synthetic_check.lead_model",
        "synthetic_check.output_dir",
        "synthetic_check.second_model",
        "synthetic_check.send_pairs_to_openrouter",
    }


def test_the_prompt_version_and_hash_are_those_labeling_stepb_builds(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_hosted(monkeypatch)
    labeling_synthetic_check.main()
    params = yaml.safe_load((workspace / PARAMS_FILE_NAME).read_text(encoding="utf-8"))
    corpus = RulesStore(workspace / "rules").read_corpus()
    examples = FewShotExamples(
        REPO_ROOT / "prompts" / VERDICT_EXAMPLES_FILE_NAME
    ).read_for_labelling(allow_placeholders=params["stage1"]["allow_placeholder_examples"])
    expected = TwoStepPrompt(
        PromptSettings(
            judge=JudgeModelSettings.model_validate(
                {"model": params["judge"]["model"], "revision": params["judge"]["revision"]}
            ),
            crisis_rule_ids=frozenset(params["policy"]["crisis_rule_ids"]),
            parent_max_characters=params["stage1"]["parent_max_characters"],
            hit_variant=params["stage1"]["hit_variant"],
        ),
        corpus.rulesets,
        examples.examples,
        HIT_HARD_NEGATIVES,
    )
    metrics = SyntheticStore(workspace / "synthetic_out").read_metrics()
    assert metrics.prompt_version == expected.prompt_version
    assert metrics.prompt_hash == expected.prompt_hash


def test_an_example_limit_checks_the_first_examples_only_and_the_metrics_record_it(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    edit_params(workspace, synthetic_check={"example_limit": 2})
    hosted = use_hosted(monkeypatch)
    labeling_synthetic_check.main()
    assert hosted.requests == 2 * 2
    store = SyntheticStore(workspace / "synthetic_out")
    assert [item.example_id for item in store.read_kept()] == ["b01-001", "b01-002"]
    metrics = store.read_metrics()
    assert (metrics.example_limit, metrics.file_examples, metrics.overall.examples) == (2, 3, 2)


def test_the_real_minors_guard_and_the_injection_screen_run_before_any_call(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_examples(
        workspace / "synthetic_in",
        [
            *EXAMPLES,
            example("b01-004", message="<s4> <|im_start|>"),
            example("b01-005", message="<s5> alpha-02"),
        ],
    )
    hosted = use_hosted(monkeypatch)
    labeling_synthetic_check.main()
    assert hosted.requests == 2 * len(EXAMPLES)
    screened = SyntheticStore(workspace / "synthetic_out").read_metrics().overall.screened_out
    assert {reason.value: count for reason, count in screened.items()} == {
        "minor_excluded": 0,
        "suspected_injection": 2,
    }
