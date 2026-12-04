import json
import logging
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import yaml

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.labeling import (
    API_KEY_VARIABLE,
    DEV_HUMAN_LABELS_FILE_NAME,
    HIT_BAKEOFF_CALLS_FILE_NAME,
    CallCache,
    CommandStore,
    HitBakeoffInputError,
    HitVariant,
    JudgeModelSettings,
    JudgeUnavailableError,
    LabelingSettings,
)
from banhammer.stages import labeling_hit_bakeoff
from dev_workspace import (
    DRAWN,
    KEY,
    MESSAGE_IDS,
    RULES,
    build_workspace,
    owner_label,
    p_yes,
    write_labels,
    write_params,
)
from judge_double import FakeJudgeBackend
from stage1_double import EvidenceBackend, is_hit_request, two_step_backend


@pytest.fixture
def workspace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    return build_workspace(monkeypatch, tmp_path)


def use_backend(
    monkeypatch: pytest.MonkeyPatch, backend: FakeJudgeBackend | EvidenceBackend
) -> list[str | None]:
    keys: list[str | None] = []

    def build(
        settings: LabelingSettings, api_key: str | None, model: JudgeModelSettings
    ) -> FakeJudgeBackend | EvidenceBackend:
        keys.append(api_key)
        return backend

    monkeypatch.setattr(labeling_hit_bakeoff, "VllmJudgeBackend", build)
    return keys


def read_report(workspace: Path, variant: str = "plain") -> dict[str, Any]:
    (path,) = (workspace / "bakeoff").glob(f"hit_bakeoff_{variant}_Qwen-Qwen3.5-9B_*.json")
    report: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return report


def test_a_run_scores_the_dev_pairs_and_writes_a_report_and_its_own_cache(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    backend = two_step_backend(p_yes)
    keys = use_backend(monkeypatch, backend)
    labeling_hit_bakeoff.main()
    assert keys == [KEY]
    assert backend.closed
    assert len(backend.requests) == len(DRAWN) * RULES
    assert all(is_hit_request(request) for request in backend.requests)
    report = read_report(workspace)
    assert (report["draw_pairs"], report["scored_pairs"], report["violation_pairs"]) == (6, 6, 3)
    assert report["hit_variant"] == "plain"
    assert report["prompt_version"].startswith("verdict-v3+")
    half = {row["threshold"]: row for row in report["overall"]["thresholds"]}[0.5]
    assert (half["true_positives"], half["false_positives"], half["false_negatives"]) == (3, 0, 0)
    assert set(report["by_half"]) == {"uniform", "hit"}
    assert len(CallCache(workspace / "cache" / HIT_BAKEOFF_CALLS_FILE_NAME)) == len(DRAWN) * RULES
    assert not (workspace / "cache" / "verdict_calls.jsonl").exists()
    assert not (workspace / "stage1").exists()
    assert "<text" not in caplog.text
    assert "<text" not in json.dumps(report)


def test_the_evidence_variant_runs_under_its_own_version_and_report(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_params(workspace, "evidence")
    backend = EvidenceBackend(two_step_backend(p_yes), lambda _target, _rule: "some words")
    use_backend(monkeypatch, backend)
    labeling_hit_bakeoff.main()
    report = read_report(workspace, "evidence")
    assert report["hit_variant"] == HitVariant.EVIDENCE.value
    assert all(r.response_schema["required"] == ["evidence", "verdict"] for r in backend.requests)


def test_a_warm_cache_needs_neither_the_judge_nor_the_key(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_backend(monkeypatch, two_step_backend(p_yes))
    labeling_hit_bakeoff.main()
    monkeypatch.delenv(API_KEY_VARIABLE)
    cold = two_step_backend(p_yes)
    use_backend(monkeypatch, cold)
    labeling_hit_bakeoff.main()
    assert cold.requests == []
    assert read_report(workspace)["calls_this_run"] == 0


def test_a_missing_key_stops_a_run_that_needs_the_judge_and_writes_no_report(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(API_KEY_VARIABLE)
    with pytest.raises(JudgeUnavailableError, match=API_KEY_VARIABLE):
        labeling_hit_bakeoff.main()
    assert not (workspace / "bakeoff").exists()


def test_the_last_record_of_a_pair_wins_and_a_skipped_record_leaves_the_pair_out(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_labels(
        workspace,
        [
            owner_label(DRAWN[0], violation=True),
            owner_label(DRAWN[1], violation=True),
            owner_label(DRAWN[2], violation=False),
            owner_label(DRAWN[3], violation=True),
            owner_label(DRAWN[4], violation=False),
            owner_label(DRAWN[5], violation=True),
            owner_label(DRAWN[0], violation=False),
            owner_label(DRAWN[1], violation=True, skipped=True),
        ],
    )
    use_backend(monkeypatch, two_step_backend(p_yes))
    labeling_hit_bakeoff.main()
    report = read_report(workspace)
    assert (report["scored_pairs"], report["skipped_pairs"], report["violation_pairs"]) == (5, 1, 2)


def test_a_run_without_the_owners_label_file_is_refused(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (workspace / "review" / "messages" / DEV_HUMAN_LABELS_FILE_NAME).unlink()
    use_backend(monkeypatch, two_step_backend(p_yes))
    with pytest.raises(HitBakeoffInputError, match="no pair of the dev draw"):
        labeling_hit_bakeoff.main()


def test_the_variant_of_stage_one_does_not_change_the_variant_of_the_bakeoff(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    document = yaml.safe_load((workspace / PARAMS_FILE_NAME).read_text(encoding="utf-8"))
    document["stage1"]["hit_variant"] = "evidence"
    (workspace / PARAMS_FILE_NAME).write_text(yaml.safe_dump(document), encoding="utf-8")
    use_backend(monkeypatch, two_step_backend(p_yes))
    labeling_hit_bakeoff.main()
    assert read_report(workspace)["hit_variant"] == "plain"


@pytest.mark.parametrize("commands", ["data/labeling/commands", "mined_commands"])
def test_a_kept_bot_command_of_either_pool_reaches_the_judge_without_its_invocation(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, commands: str
) -> None:
    stripped_id = MESSAGE_IDS[1]
    CommandStore(workspace / commands).write_texts(
        pl.DataFrame(
            {"message_id": [stripped_id], "text": [f"<cut {stripped_id}>"], "invocation": [".t"]}
        )
    )
    backend = two_step_backend(p_yes)
    use_backend(monkeypatch, backend)
    labeling_hit_bakeoff.main()
    users = [request.user for request in backend.requests]
    assert any("cut discord" in user for user in users)
    assert not any(f"text {stripped_id}" in user for user in users)
