import json
import re
from typing import Any

from compose_files import judge_command, load_yaml

COMMIT_HASH = re.compile(r"[0-9a-f]{40}")
MODEL = "Qwen/Qwen3.5-9B"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"  # pragma: allowlist secret
OVERRIDE = "compose.judge-9b.yaml"
ADDED_FLAGS = {
    "quantization",
    "default-chat-template-kwargs",
    "limit-mm-per-prompt",
    "max-num-seqs",
}


def override_command() -> tuple[str, dict[str, str]]:
    model, *options = load_yaml(OVERRIDE)["services"]["judge"]["command"]
    flags = {
        key.removeprefix("--"): value
        for key, _, value in (option.partition("=") for option in options)
    }
    return model, flags


def test_the_override_serves_qwen35_9b_at_its_pinned_commit() -> None:
    model, flags = override_command()
    assert model == MODEL
    assert flags["revision"] == REVISION
    assert flags["tokenizer-revision"] == REVISION
    assert COMMIT_HASH.fullmatch(flags["revision"])


def test_the_override_runs_it_as_the_d39_experiment_did() -> None:
    flags = override_command()[1]
    assert flags["quantization"] == "fp8"
    assert json.loads(flags["default-chat-template-kwargs"]) == {"enable_thinking": False}
    assert json.loads(flags["limit-mm-per-prompt"]) == {"image": 0, "video": 0}
    assert flags["max-num-seqs"] == "64"
    assert "kv-cache-dtype" not in flags


def test_the_override_keeps_every_flag_of_the_default_judge_and_adds_only_the_9b_ones() -> None:
    base = judge_command()[1]
    flags = override_command()[1]
    assert flags.keys() == base.keys() | ADDED_FLAGS
    assert flags["max-model-len"] == base["max-model-len"]
    assert flags["generation-config"] == base["generation-config"]


def test_the_override_changes_only_the_command_of_the_judge_service() -> None:
    document: dict[str, Any] = load_yaml(OVERRIDE)
    assert list(document) == ["services"]
    assert list(document["services"]) == ["judge"]
    assert list(document["services"]["judge"]) == ["command"]


def test_the_override_takes_a_share_of_gpu_memory_below_the_whole_card() -> None:
    assert 0 < float(override_command()[1]["gpu-memory-utilization"]) < 1
