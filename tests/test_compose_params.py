import re

import pytest

from banhammer.labeling.constants import (
    JUDGE_START_COMMANDS,
    LARGE_JUDGE_START_COMMAND,
    SMALL_JUDGE_START_COMMAND,
)
from compose_files import judge_command, judge_params, override_command

COMMIT_HASH = re.compile(r"[0-9a-f]{40}")
SERVED_BY = {"judge_7b": judge_command, "judge": override_command}


@pytest.fixture(params=sorted(SERVED_BY))
def served(request: pytest.FixtureRequest) -> tuple[dict[str, object], dict[str, str], str]:
    section: str = request.param
    model, flags = SERVED_BY[section]()
    return judge_params(section), flags, model


def test_compose_model_equals_params(
    served: tuple[dict[str, object], dict[str, str], str],
) -> None:
    params, _flags, model = served
    assert model == params["model"]


def test_compose_revisions_equal_params(
    served: tuple[dict[str, object], dict[str, str], str],
) -> None:
    params, flags, _model = served
    assert flags["revision"] == params["revision"]
    assert flags["tokenizer-revision"] == params["tokenizer_revision"]


def test_compose_context_length_equals_params(
    served: tuple[dict[str, object], dict[str, str], str],
) -> None:
    params, flags, _model = served
    assert int(flags["max-model-len"]) == params["max_model_len"]


def test_compose_gpu_memory_utilization_equals_params(
    served: tuple[dict[str, object], dict[str, str], str],
) -> None:
    params, flags, _model = served
    assert float(flags["gpu-memory-utilization"]) == params["gpu_memory_utilization"]


@pytest.mark.parametrize("section", sorted(SERVED_BY))
def test_revisions_are_full_commit_hashes(section: str) -> None:
    params = judge_params(section)
    assert COMMIT_HASH.fullmatch(str(params["revision"]))
    assert COMMIT_HASH.fullmatch(str(params["tokenizer_revision"]))


def test_each_model_has_the_command_that_serves_it() -> None:
    small = judge_params("judge_7b")["model"]
    large = judge_params("judge")["model"]
    assert small != large
    assert {
        small: SMALL_JUDGE_START_COMMAND,
        large: LARGE_JUDGE_START_COMMAND,
    } == JUDGE_START_COMMANDS
    assert "compose.judge-9b.yaml" in LARGE_JUDGE_START_COMMAND
