import json
import logging
from pathlib import Path

import pytest

from banhammer.models.constants import (
    ENVIRONMENT_FILE_NAME,
    GIT_COMMIT_FILE_NAME,
    LOCK_FILE_NAME,
    RUN_LOG_FILE_NAME,
    TIMING_FILE_NAME,
)
from banhammer.models.run_record import EnvironmentCollector, RunRecord, RunRecorder, RunTiming
from banhammer.models.training_store import TrainingDataDigest

DIGEST = TrainingDataDigest(rulesets_sha256="a" * 64, examples_sha256="b" * 64)
logger = logging.getLogger("banhammer.test_run_record")


def collected(directory: Path):
    return EnvironmentCollector(directory).collect("org/model", "c" * 40, DIGEST, 7)


def test_the_environment_names_the_model_the_data_the_lock_and_the_commit(tmp_path: Path) -> None:
    (tmp_path / LOCK_FILE_NAME).write_bytes(b"lock")
    (tmp_path / GIT_COMMIT_FILE_NAME).write_text("abc123-dirty\n", encoding="utf-8")
    environment = collected(tmp_path)
    assert environment.model_id == "org/model"
    assert environment.model_revision == "c" * 40
    assert environment.training_data == DIGEST
    assert environment.git_commit == "abc123-dirty"
    assert len(environment.uv_lock_sha256 or "") == 64
    assert environment.torch_version
    assert environment.seed == 7


def test_an_environment_without_a_lock_or_a_commit_says_so(tmp_path: Path) -> None:
    environment = collected(tmp_path)
    assert environment.uv_lock_sha256 is None
    assert environment.git_commit == "unknown"


def test_the_log_tees_the_info_lines_of_the_block_and_stops_after_it(tmp_path: Path) -> None:
    with RunRecorder(tmp_path, RunRecord()):
        logger.info("inside %d", 1)
    logger.info("after")
    log = (tmp_path / RUN_LOG_FILE_NAME).read_text(encoding="utf-8")
    assert "inside 1" in log
    assert "after" not in log


def test_the_root_level_is_restored_after_the_block(tmp_path: Path) -> None:
    root = logging.getLogger()
    before = root.level
    with RunRecorder(tmp_path, RunRecord()):
        assert root.level <= logging.INFO
    assert root.level == before


def test_the_timing_has_a_phase_per_name_and_a_cost_at_the_price(tmp_path: Path) -> None:
    with RunRecorder(tmp_path, RunRecord(price_per_hour=3600.0)) as recorder:
        with recorder.phase("train"):
            pass
        with recorder.phase("train"):
            pass
        recorder.add_seconds("setup", 2.0)
    timing = RunTiming.model_validate_json((tmp_path / TIMING_FILE_NAME).read_text())
    assert set(timing.phases) == {"train", "setup"}
    assert timing.phases["setup"] == pytest.approx(2.0)
    assert timing.total_seconds >= 2.0
    assert sum(timing.phases.values()) <= timing.total_seconds + 1e-6
    assert timing.estimated_cost_usd == pytest.approx(timing.total_seconds)


def test_without_a_price_there_is_no_cost(tmp_path: Path) -> None:
    with RunRecorder(tmp_path, RunRecord()):
        pass
    timing = json.loads((tmp_path / TIMING_FILE_NAME).read_text())
    assert timing["estimated_cost_usd"] is None
    assert not (tmp_path / ENVIRONMENT_FILE_NAME).exists()


def test_a_failed_run_still_writes_its_timing_and_closes_its_log(tmp_path: Path) -> None:
    handlers = len(logging.getLogger().handlers)
    with (
        pytest.raises(RuntimeError),
        RunRecorder(tmp_path, RunRecord()) as recorder,
        recorder.phase("train"),
    ):
        message = "boom"
        raise RuntimeError(message)
    assert (tmp_path / TIMING_FILE_NAME).is_file()
    assert "train" in json.loads((tmp_path / TIMING_FILE_NAME).read_text())["phases"]
    assert len(logging.getLogger().handlers) == handlers
