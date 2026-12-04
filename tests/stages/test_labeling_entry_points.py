import json
import logging
import stat
from pathlib import Path
from typing import Any

import httpx2
import polars as pl
import pytest
import yaml

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.labeling import (
    API_KEY_VARIABLE,
    STAGE1_LABELS_FILE_NAME,
    BudgetExceededError,
    CallCache,
    JudgeRequest,
    JudgeUnavailableError,
    LabelingSettings,
    Stage1LabelsSchema,
    VerdictExamplesError,
    VllmJudgeBackend,
)
from banhammer.messages import validate_frame
from banhammer.rules import RuleCorpus, RulesStore
from banhammer.stages import labeling_pilot_export, labeling_stage1
from judge_double import FakeJudgeBackend
from stage1_double import alpha_ruleset, beta_ruleset, pairs_frame, stage1_answer

REPO_ROOT = Path(__file__).resolve().parents[2]
KEY = "k" * 40  # pragma: allowlist secret
COUNT = 60
MESSAGE_IDS = [f"m{n:03d}" for n in range(COUNT)]
PAIR_IDS = [
    f"{'alpha' if n % 2 else 'beta'}|{message_id}" for n, message_id in enumerate(MESSAGE_IDS)
]
VERDICTS = [("V0", 0), ("V1", 1), ("V2", 2), ("V3", 3)]


def answer_by_message_number(request: JudgeRequest) -> str:
    message = json.loads(request.user.split("\n")[-1])
    verdict, severity = VERDICTS[int(message.removeprefix("<text m")[:3]) % 4]
    first_rule = json.loads(request.user.split("\n")[1])[0]
    return stage1_answer([] if verdict == "V0" else [first_rule], verdict, severity, 0.95)


def write_params(directory: Path, **stage1: object) -> None:
    document: dict[str, Any] = yaml.safe_load(
        (REPO_ROOT / PARAMS_FILE_NAME).read_text(encoding="utf-8")
    )
    document["messages"]["output_dir"] = "pool"
    document["rules"]["output_dir"] = "rules"
    document["pairing"]["output_dir"] = "pairs"
    document["labeling"] |= {"cache_dir": "cache", "retry_delay": 0}
    document["stage1"] |= {
        "output_dir": "stage1",
        "prompts_dir": str(REPO_ROOT / "prompts"),
        "max_calls": 500,
        "allow_placeholder_examples": False,
    } | stage1
    document["pilot"] |= {
        "review_dir": "review/messages/pilot",
        "size": 20,
        "dev_size": 20,
        "min_per_class": 3,
    }
    (directory / PARAMS_FILE_NAME).write_text(yaml.safe_dump(document), encoding="utf-8")


@pytest.fixture
def workspace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    write_params(tmp_path)
    (tmp_path / "pool").mkdir()
    pl.DataFrame(
        {"message_id": MESSAGE_IDS, "text": [f"<text {message_id}>" for message_id in MESSAGE_IDS]}
    ).write_parquet(tmp_path / "pool" / "messages.parquet")
    RulesStore(tmp_path / "rules").write_corpus(
        RuleCorpus(rulesets=(alpha_ruleset(), beta_ruleset()))
    )
    (tmp_path / "pairs").mkdir()
    pairs = pairs_frame(
        [{"pair_id": pair_id, "fold": fold} for pair_id in PAIR_IDS for fold in (1, 2)]
    )
    pairs.write_parquet(tmp_path / "pairs" / "pairs.parquet")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(API_KEY_VARIABLE, KEY)
    return tmp_path


def use_backend(monkeypatch: pytest.MonkeyPatch, backend: FakeJudgeBackend) -> list[str | None]:
    keys: list[str | None] = []

    def build(settings: LabelingSettings, api_key: str | None) -> FakeJudgeBackend:
        keys.append(api_key)
        return backend

    monkeypatch.setattr(labeling_stage1, "VllmJudgeBackend", build)
    return keys


def test_a_run_writes_the_validated_labels_the_metrics_and_the_cache(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    backend = FakeJudgeBackend(answer_by_message_number)
    keys = use_backend(monkeypatch, backend)
    labeling_stage1.main()
    assert keys == [KEY]
    assert backend.closed
    assert len(backend.requests) == COUNT
    labels = pl.read_parquet(workspace / "stage1" / STAGE1_LABELS_FILE_NAME)
    validate_frame(Stage1LabelsSchema, labels)
    assert labels.height == COUNT
    assert set(labels["verdict"]) == {"V0", "V1", "V2", "V3"}
    (prompt_hash,) = set(labels["prompt_hash"])
    assert set(labels["prompt_version"]) == {f"verdict-v1+{prompt_hash}"}
    metrics = json.loads((workspace / "stage1" / "stage1_metrics.json").read_text("utf-8"))
    assert metrics["pairs"] == COUNT
    assert metrics["examples_are_placeholders"] is False
    assert metrics["triggers"]["overall"]["pairs"] == COUNT
    assert metrics["prompt_hash"] == prompt_hash
    assert metrics["position_bias"]["overall"]["cited"] > 0
    assert set(metrics["position_bias"]["by_verdict"]) == {"V1", "V2", "V3"}
    assert len(CallCache(workspace / "cache" / "verdict_calls.jsonl")) == COUNT
    assert "<text" not in caplog.text


def test_a_warm_cache_needs_neither_the_judge_nor_the_key(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_backend(monkeypatch, FakeJudgeBackend(answer_by_message_number))
    labeling_stage1.main()
    monkeypatch.delenv(API_KEY_VARIABLE)

    def build(settings: LabelingSettings, api_key: str | None) -> VllmJudgeBackend:
        def unreachable(_request: httpx2.Request) -> httpx2.Response:
            raise AssertionError

        return VllmJudgeBackend(settings, api_key, httpx2.MockTransport(unreachable))

    monkeypatch.setattr(labeling_stage1, "VllmJudgeBackend", build)
    labeling_stage1.main()
    again = pl.read_parquet(workspace / "stage1" / STAGE1_LABELS_FILE_NAME)
    assert set(again["answer_source"]) == {"cache"}


def test_a_missing_key_stops_a_run_that_needs_the_judge(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(API_KEY_VARIABLE)
    with pytest.raises(JudgeUnavailableError, match=API_KEY_VARIABLE):
        labeling_stage1.main()
    assert not (workspace / "stage1").exists()


def test_placeholder_examples_are_refused_unless_the_run_is_marked_as_a_smoke_run(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stand_ins = workspace / "stand_in_prompts"
    stand_ins.mkdir()
    tracked = json.loads((REPO_ROOT / "prompts" / "verdict_examples.json").read_text("utf-8"))
    (stand_ins / "verdict_examples.json").write_text(
        json.dumps(tracked | {"placeholder": True}), encoding="utf-8"
    )
    write_params(workspace, prompts_dir=str(stand_ins))
    backend = FakeJudgeBackend(answer_by_message_number)
    use_backend(monkeypatch, backend)
    with pytest.raises(VerdictExamplesError, match="placeholders"):
        labeling_stage1.main()
    assert backend.requests == []
    assert not (workspace / "stage1").exists()
    assert not (workspace / "cache").exists()
    write_params(workspace, prompts_dir=str(stand_ins), allow_placeholder_examples=True)
    labeling_stage1.main()
    metrics = json.loads((workspace / "stage1" / "stage1_metrics.json").read_text("utf-8"))
    assert metrics["examples_are_placeholders"] is True


def test_the_budget_stop_keeps_the_calls_and_a_rerun_finishes(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_params(workspace, max_calls=10)
    use_backend(monkeypatch, FakeJudgeBackend(answer_by_message_number))
    with pytest.raises(BudgetExceededError):
        labeling_stage1.main()
    assert len(CallCache(workspace / "cache" / "verdict_calls.jsonl")) == 10
    assert not (workspace / "stage1").exists()
    write_params(workspace, max_calls=500)
    backend = FakeJudgeBackend(answer_by_message_number)
    use_backend(monkeypatch, backend)
    labeling_stage1.main()
    assert len(backend.requests) == COUNT - 10


def test_the_pilot_export_draws_from_the_labels_and_writes_where_git_ignores(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_backend(monkeypatch, FakeJudgeBackend(answer_by_message_number))
    labeling_stage1.main()
    labeling_pilot_export.main()
    review = workspace / "review" / "messages" / "pilot"
    export = [
        json.loads(line) for line in (review / "pilot_export.jsonl").read_text("utf-8").splitlines()
    ]
    strata = [
        json.loads(line) for line in (review / "pilot_strata.jsonl").read_text("utf-8").splitlines()
    ]
    dev = [
        json.loads(line)
        for line in (review / "pilot_dev_ids.jsonl").read_text("utf-8").splitlines()
    ]
    assert (len(export), len(strata), len(dev)) == (20, 20, 20)
    assert not {item["pair_id"] for item in export} & {row["pair_id"] for row in dev}
    assert all(
        set(item) == {"pair_id", "ruleset_id", "rules", "parent", "message"} for item in export
    )
    report = json.loads((workspace / "stage1" / "pilot_report.json").read_text("utf-8"))
    assert (report["pilot"], report["dev"]) == (20, 20)
    assert report["unanswered_excluded"] == 0
    assert stat.S_IMODE(review.stat().st_mode) == 0o700
    for name in ("pilot_export.jsonl", "pilot_strata.jsonl", "pilot_dev_ids.jsonl"):
        assert stat.S_IMODE((review / name).stat().st_mode) == 0o600
    assert sorted(path.name for path in review.iterdir()) == [
        "pilot_dev_ids.jsonl",
        "pilot_export.jsonl",
        "pilot_strata.jsonl",
    ]


def test_the_pilot_export_without_stage_one_labels_fails_before_writing(
    workspace: Path,
) -> None:
    with pytest.raises(FileNotFoundError):
        labeling_pilot_export.main()
    assert not (workspace / "review").exists()
