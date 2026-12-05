import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from banhammer.core.constants import Verdict
from banhammer.evaluation import parse_frame, pool_folds
from banhammer.models.all_data_report import AllDataProvenance, GuardAllDataReport
from banhammer.models.constants import (
    ALL_DATA_REPORT_FILE_NAME,
    CALIBRATION_FILE_NAME,
    ENVIRONMENT_FILE_NAME,
    FOLD_REPORT_FILE_NAME,
    PREDICTIONS_FILE_NAME,
    RUN_LOG_FILE_NAME,
    STEPS_DIRECTORY_NAME,
    TIMING_FILE_NAME,
    TRUNCATED_PAIRS_FILE_NAME,
)
from banhammer.models.errors import (
    CalibrationError,
    GuardInputTooLongError,
    WallClockLimitError,
)
from banhammer.models.guard_fold_runner import GuardFoldRunner
from banhammer.models.guard_input_builder import GuardInputBuilder
from banhammer.models.run_record import EnvironmentCollector, RunRecord, RunTiming
from banhammer.models.synthetic_training_data import SyntheticSpec, SyntheticTrainingData
from banhammer.models.temperature import Calibration, TemperatureScaler
from banhammer.models.training_store import TrainingDataDigest
from banhammer.models.truncated_pairs import TruncatedPairs
from banhammer.models.wall_clock import WallClock
from guard_tiny import WORD_COUNT, llama_tokenizer, tiny_llama, word
from models_guard import CONTEXT_TOKENS, run_settings, synthetic_data, vocabulary

pytest.importorskip("peft")

from banhammer.models.guard_adapter import attach_lora

CPU = torch.device("cpu")


def runner(
    clock: WallClock | None = None, record: RunRecord | None = None, **changes: object
) -> GuardFoldRunner:
    run = run_settings(record, **changes)
    return GuardFoldRunner(
        run,
        GuardInputBuilder(
            llama_tokenizer(), vocabulary(), run.guard.max_length, run.guard.context_max_tokens
        ),
        lambda: attach_lora(tiny_llama(), run.guard.lora),
        CPU,
        clock or WallClock(1e9, 1e9),
    )


def test_a_fold_writes_the_adapter_the_predictions_the_calibration_and_the_report(
    tmp_path: Path,
) -> None:
    runner().run(synthetic_data(), 1, tmp_path)
    fold = tmp_path / "fold_1"
    for name in (
        PREDICTIONS_FILE_NAME,
        CALIBRATION_FILE_NAME,
        FOLD_REPORT_FILE_NAME,
        "metrics.json",
        "adapter/adapter_model.safetensors",
        "adapter/adapter_config.json",
    ):
        assert (fold / name).is_file(), name


def test_the_predictions_cover_exactly_the_test_rows_and_evaluation_accepts_them(
    tmp_path: Path,
) -> None:
    study = synthetic_data()
    runner().run(study, 1, tmp_path)
    frame = pl.read_parquet(tmp_path / "fold_1" / PREDICTIONS_FILE_NAME)
    test = study.fold(1).test
    assert frame["pair_id"].to_list() == [item.pair_id for item in test]
    assert parse_frame(frame).size == frame.height
    rules = {ruleset.ruleset_id: set(ruleset.rule_ids) for ruleset in study.rulesets}
    for row in frame.iter_rows(named=True):
        if row["pred_verdict"] == Verdict.V0.value:
            assert row["pred_rule"] is None
            assert row["pred_severity"] == 0
        else:
            assert row["pred_rule"] in rules[row["ruleset_id"]]
            assert row["pred_severity"] >= 1


def test_the_report_counts_the_rows_and_their_fit_to_the_window(tmp_path: Path) -> None:
    study = synthetic_data()
    report = runner().run(study, 1, tmp_path)
    assert report.n_test == len(study.fold(1).test)
    assert [item.role for item in report.lengths] == ["train", "validation", "test"]
    assert all(item.window == 700 for item in report.lengths)
    assert [item.rows for item in report.lengths] == [
        report.n_train,
        report.n_validation,
        report.n_test,
    ]
    assert all(item.max_tokens > CONTEXT_TOKENS for item in report.lengths)
    written = json.loads((tmp_path / "fold_1" / FOLD_REPORT_FILE_NAME).read_text())
    assert written["n_test"] == report.n_test
    assert not report.outcome.timed_out


def test_the_same_seed_gives_the_same_predictions(tmp_path: Path) -> None:
    study = synthetic_data()
    runner().run(study, 1, tmp_path / "a")
    runner().run(study, 1, tmp_path / "b")
    first = pl.read_parquet(tmp_path / "a" / "fold_1" / PREDICTIONS_FILE_NAME)
    second = pl.read_parquet(tmp_path / "b" / "fold_1" / PREDICTIONS_FILE_NAME)
    assert first.equals(second)


class StepClock:
    def __init__(self) -> None:
        self.now = -1.0

    def __call__(self) -> float:
        self.now += 1.0
        return self.now


def test_a_clock_that_runs_out_in_training_stops_it_but_the_fold_is_still_written(
    tmp_path: Path,
) -> None:
    report = runner(WallClock(1e9, 1.5, StepClock())).run(synthetic_data(), 1, tmp_path)
    assert report.outcome.timed_out
    assert report.outcome.epochs[0].partial
    assert (tmp_path / "fold_1" / PREDICTIONS_FILE_NAME).is_file()


def test_no_fold_starts_once_the_training_time_is_used_up(tmp_path: Path) -> None:
    calls: list[int] = []
    run = run_settings()
    guard_runner = GuardFoldRunner(
        run,
        GuardInputBuilder(llama_tokenizer(), vocabulary(), 700, CONTEXT_TOKENS),
        lambda: calls.append(1) or tiny_llama(),  # type: ignore[func-returns-value]
        CPU,
        WallClock(1e9, 0.0),
    )
    with pytest.raises(WallClockLimitError, match="fold 1"):
        guard_runner.run(synthetic_data(), 1, tmp_path)
    with pytest.raises(WallClockLimitError, match="all data"):
        guard_runner.run_all_data(synthetic_data(), tmp_path, provenance())
    assert not calls
    assert list(tmp_path.iterdir()) == []


def test_two_folds_pool_into_one_evaluation_frame(tmp_path: Path) -> None:
    study = synthetic_data()
    for fold in (1, 2):
        runner().run(study, fold, tmp_path)
    frames = {
        fold: pl.read_parquet(tmp_path / f"fold_{fold}" / PREDICTIONS_FILE_NAME) for fold in (1, 2)
    }
    assert pool_folds(frames).height == sum(frame.height for frame in frames.values())


def test_a_validation_set_too_small_for_the_temperature_is_refused_before_a_model_loads(
    tmp_path: Path,
) -> None:
    factory_calls: list[int] = []
    run = run_settings()
    strict = type(run)(
        run.guard, run.training.model_copy(update={"min_calibration_rows": 10_000}), run.seed
    )
    guard_runner = GuardFoldRunner(
        strict,
        GuardInputBuilder(llama_tokenizer(), vocabulary(), 700, CONTEXT_TOKENS),
        lambda: factory_calls.append(1) or tiny_llama(),  # type: ignore[func-returns-value]
        CPU,
        WallClock(1e9, 1e9),
    )
    with pytest.raises(CalibrationError):
        guard_runner.run(synthetic_data(), 1, tmp_path)
    assert not factory_calls


def test_rules_that_leave_no_room_for_a_message_stop_the_fold_before_it_trains(
    tmp_path: Path,
) -> None:
    with pytest.raises(GuardInputTooLongError):
        runner(max_length=200).run(synthetic_data(), 1, tmp_path)


def test_the_temperature_is_fitted_with_the_importance_weights_of_the_validation_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[torch.Tensor, torch.Tensor | None]] = []
    real_fit = TemperatureScaler.fit

    def spy(
        self: TemperatureScaler,
        logits: torch.Tensor,
        targets: torch.Tensor,
        weights: torch.Tensor | None = None,
        severity_log_probabilities: torch.Tensor | None = None,
    ) -> Calibration:
        seen.append((targets, weights))
        return real_fit(self, logits, targets, weights, severity_log_probabilities)

    monkeypatch.setattr(TemperatureScaler, "fit", spy)
    thinned = SyntheticTrainingData(
        tuple(word(index) for index in range(WORD_COUNT)), np.random.default_rng(0)
    ).build(SyntheticSpec(n_rulesets=6, messages_per_ruleset=30, negative_inclusion=0.25))
    report = runner().run(thinned, 1, tmp_path)
    ((targets, weights),) = seen
    assert weights is not None
    assert weights.shape == (report.n_validation,)
    assert torch.equal(weights, torch.where(targets == 0, 4.0, 1.0))
    assert (weights == 4.0).any()


def provenance() -> AllDataProvenance:
    return AllDataProvenance(
        kind="qlora",
        base_model="org/tiny-llama",
        base_revision="b" * 40,
        format_version="guard-code-v1",
        training_data=TrainingDataDigest(rulesets_sha256="a" * 64, examples_sha256="c" * 64),
        seed=7,
    )


def test_the_all_data_run_writes_the_adapter_calibration_and_report_but_no_predictions(
    tmp_path: Path,
) -> None:
    study = synthetic_data()
    report = runner().run_all_data(study, tmp_path, provenance())
    directory = tmp_path / "all"
    for name in (
        CALIBRATION_FILE_NAME,
        ALL_DATA_REPORT_FILE_NAME,
        "metrics.json",
        "adapter/adapter_model.safetensors",
        "adapter/adapter_config.json",
    ):
        assert (directory / name).is_file(), name
    assert not (directory / PREDICTIONS_FILE_NAME).exists()
    assert report.sizes.n_pairs == len({item.pair_id for item in study.examples})
    assert all(item.role != "test" for item in report.lengths)
    assert report.format_version == "guard-code-v1"
    written = GuardAllDataReport.model_validate_json(
        (directory / ALL_DATA_REPORT_FILE_NAME).read_text(encoding="utf-8")
    )
    assert written == report


def test_an_all_data_run_whose_clock_runs_out_in_training_is_still_calibrated_and_written(
    tmp_path: Path,
) -> None:
    report = runner(WallClock(1e9, 1.5, StepClock())).run_all_data(
        synthetic_data(), tmp_path, provenance()
    )
    assert report.outcome.timed_out
    assert (tmp_path / "all" / CALIBRATION_FILE_NAME).is_file()


def test_the_rows_the_window_cut_are_listed_by_pair_id_with_what_was_cut(tmp_path: Path) -> None:
    study = synthetic_data()
    report = runner(max_length=275).run(study, 1, tmp_path)
    listed = TruncatedPairs.model_validate_json(
        (tmp_path / "fold_1" / TRUNCATED_PAIRS_FILE_NAME).read_text(encoding="utf-8")
    )
    by_role = {
        role: [p for p in listed.pairs if p.role == role]
        for role in ("train", "validation", "test")
    }
    for length in report.lengths:
        assert sum(p.message_cut for p in by_role[length.role]) == length.message_truncated
        assert sum(p.parent_cut for p in by_role[length.role]) == (
            length.parent_shortened + length.parent_dropped
        )
    assert listed.pairs
    known = {item.pair_id for item in study.examples}
    assert {p.pair_id for p in listed.pairs} <= known
    assert all(p.message_cut or p.parent_cut for p in listed.pairs)


def test_every_row_trains_and_validates_whatever_its_length(tmp_path: Path) -> None:
    study = synthetic_data()
    report = runner(max_length=275).run(study, 1, tmp_path)
    assert report.n_train + report.n_validation + report.n_dropped_by_inner_split == len(
        study.fold(1).train
    )
    assert report.lengths[0].rows == report.n_train
    assert report.lengths[1].rows == report.n_validation


def test_a_run_keeps_its_log_environment_timing_and_step_metrics(tmp_path: Path) -> None:
    study = synthetic_data()
    record = RunRecord(
        environment=EnvironmentCollector(tmp_path).collect(
            "org/tiny-llama",
            "b" * 40,
            TrainingDataDigest(rulesets_sha256="a" * 64, examples_sha256="c" * 64),
            7,
        ),
        price_per_hour=0.89,
    )
    runner(record=record).run(study, 1, tmp_path)
    fold = tmp_path / "fold_1"
    log = (fold / RUN_LOG_FILE_NAME).read_text(encoding="utf-8")
    assert "fold 1:" in log
    timing = RunTiming.model_validate_json((fold / TIMING_FILE_NAME).read_text(encoding="utf-8"))
    assert {"setup", "train", "calibrate", "score"} <= set(timing.phases)
    assert timing.estimated_cost_usd == pytest.approx(0.89 * timing.total_seconds / 3600.0)
    environment = json.loads((fold / ENVIRONMENT_FILE_NAME).read_text(encoding="utf-8"))
    assert environment["model_id"] == "org/tiny-llama"
    assert environment["training_data"]["examples_sha256"] == "c" * 64
    steps = fold / STEPS_DIRECTORY_NAME / "plots" / "metrics" / "train" / "step_loss.tsv"
    assert len(steps.read_text(encoding="utf-8").splitlines()) > 2


def test_no_file_of_a_run_holds_message_text(tmp_path: Path) -> None:
    study = synthetic_data()
    runner().run(study, 1, tmp_path)
    texts = {item.message.text for item in study.examples}
    texts |= {item.message.parent for item in study.examples if item.message.parent}
    for path in (tmp_path / "fold_1").rglob("*"):
        if path.suffix in {".log", ".json", ".tsv", ".yaml"}:
            content = path.read_text(encoding="utf-8")
            assert not any(text in content for text in texts), path.name


def test_the_billed_total_includes_the_startup_and_the_cost_is_of_that_total(
    tmp_path: Path,
) -> None:
    record = RunRecord(price_per_hour=3600.0, startup_seconds=7.0)
    runner(record=record).run(synthetic_data(), 1, tmp_path)
    timing = RunTiming.model_validate_json(
        (tmp_path / "fold_1" / TIMING_FILE_NAME).read_text(encoding="utf-8")
    )
    assert timing.total_seconds >= 7.0
    assert timing.phases["setup"] >= 7.0
    assert timing.estimated_cost_usd == pytest.approx(timing.total_seconds)
    assert sum(timing.phases.values()) <= timing.total_seconds + 1e-6
