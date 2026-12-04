import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
import yaml

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.evaluation import parse_frame, pool_folds
from banhammer.models.checkpoints import CheckpointStore
from banhammer.models.classifier import RuleConditionedClassifier
from banhammer.models.constants import (
    CALIBRATION_FILE_NAME,
    CHECKPOINT_FILE_NAME,
    FOLD_REPORT_FILE_NAME,
    PREDICTIONS_FILE_NAME,
    ModelKind,
)
from banhammer.models.errors import CalibrationError, TrainingDataError
from banhammer.models.fold_runner import FoldReport, FoldRunner, RunSettings
from banhammer.models.input_builder import InputBuilder
from banhammer.models.loaded_encoder import LoadedEncoder
from banhammer.models.settings import TrainingSettings
from banhammer.models.synthetic_training_data import SyntheticSpec, SyntheticTrainingData
from banhammer.models.temperature import Calibration, TemperatureScaler
from banhammer.models.training_records import TrainingData
from models_tiny import (
    HIDDEN_SIZE,
    PAD_ID,
    WORD_COUNT,
    models_settings,
    tiny_encoder,
    tiny_tokenizer,
    word,
)

CPU = torch.device("cpu")
REPOSITORY = Path(__file__).resolve().parents[2]
PARAMS = yaml.safe_load((REPOSITORY / PARAMS_FILE_NAME).read_text(encoding="utf-8"))
SPEC = SyntheticSpec(n_rulesets=6, messages_per_ruleset=30)


def training() -> TrainingSettings:
    return TrainingSettings.model_validate(
        {
            **PARAMS["training"],
            "learning_rate": 0.003,
            "warmup_steps": 0,
            "max_epochs": 3,
            "patience": 3,
            "accumulation_batches": 1,
            "min_calibration_rows": 1,
            "validation": {"ruleset_share": 0.34, "channel_share": 0.34},
        }
    )


def data(seed: int = 0) -> TrainingData:
    vocabulary = tuple(word(index) for index in range(WORD_COUNT))
    return SyntheticTrainingData(vocabulary, np.random.default_rng(seed)).build(SPEC)


class EncoderSource:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self) -> LoadedEncoder:
        self.calls += 1
        torch.manual_seed(0)
        module = tiny_encoder()
        return LoadedEncoder(
            model_id="org/tiny",
            module=module,
            hidden_size=HIDDEN_SIZE,
            vocab_size=module.config.vocab_size,
            pad_token_id=PAD_ID,
            attention="sdpa",
            special_token_ids=frozenset({0, 1, 2, 3}),
            start_token_id=0,
            end_token_id=2,
        )


def runner(kind: ModelKind = ModelKind.RULE_CONDITIONED, source: EncoderSource | None = None):
    return FoldRunner(
        RunSettings(training=training(), models=models_settings(), seed=7),
        InputBuilder(tiny_tokenizer(), models_settings().layout),
        source or EncoderSource(),
        CPU,
        kind,
    )


def test_a_fold_writes_its_checkpoint_predictions_calibration_and_report(tmp_path: Path) -> None:
    runner().run(data(), 1, tmp_path)
    fold = tmp_path / "fold_1"
    for name in (
        CHECKPOINT_FILE_NAME,
        PREDICTIONS_FILE_NAME,
        CALIBRATION_FILE_NAME,
        FOLD_REPORT_FILE_NAME,
        "metrics.json",
    ):
        assert (fold / name).is_file(), name


def test_the_predictions_cover_exactly_the_test_rows_and_evaluation_accepts_them(
    tmp_path: Path,
) -> None:
    study = data()
    runner().run(study, 1, tmp_path)
    frame = pl.read_parquet(tmp_path / "fold_1" / PREDICTIONS_FILE_NAME)
    assert sorted(frame["pair_id"].to_list()) == sorted(item.pair_id for item in study.fold(1).test)
    assert parse_frame(frame).size == frame.height
    assert "held_out" in frame["split"].to_list()


def test_two_folds_pool_into_one_evaluation_frame(tmp_path: Path) -> None:
    study = data()
    source = EncoderSource()
    for fold in (1, 2):
        runner(source=source).run(study, fold, tmp_path)
    pooled = pool_folds(
        {
            fold: pl.read_parquet(tmp_path / f"fold_{fold}" / PREDICTIONS_FILE_NAME)
            for fold in (1, 2)
        }
    )
    assert parse_frame(pooled).size == pooled.height


def test_each_run_starts_from_a_fresh_encoder(tmp_path: Path) -> None:
    source = EncoderSource()
    runner(source=source).run(data(), 1, tmp_path)
    assert source.calls == 1


def test_the_report_names_the_sizes_the_outcome_and_the_temperature(tmp_path: Path) -> None:
    study = data()
    report = runner().run(study, 1, tmp_path)
    written = FoldReport.model_validate_json(
        (tmp_path / "fold_1" / FOLD_REPORT_FILE_NAME).read_text(encoding="utf-8")
    )
    assert written == report
    assert report.fold == 1
    assert report.kind is ModelKind.RULE_CONDITIONED
    assert report.n_test == len(study.fold(1).test)
    assert report.n_train + report.n_validation + report.n_dropped_by_inner_split == len(
        study.fold(1).train
    )
    assert report.n_dropped_synthetic_by_inner_split == 0
    assert report.n_validation > 0
    assert 1 <= report.outcome.best_epoch <= 3
    calibration = json.loads(
        (tmp_path / "fold_1" / CALIBRATION_FILE_NAME).read_text(encoding="utf-8")
    )
    assert calibration["temperature"] == report.calibration.temperature
    assert 0.0 <= report.off_grid_share <= 1.0


def test_the_dvclive_summary_holds_the_fit_of_the_fold(tmp_path: Path) -> None:
    report = runner().run(data(), 1, tmp_path)
    summary = json.loads((tmp_path / "fold_1" / "metrics.json").read_text(encoding="utf-8"))
    assert summary["temperature"] == report.calibration.temperature
    assert summary["best_epoch"] == report.outcome.best_epoch
    assert "loss" in summary["train"]


def test_the_same_seed_gives_the_same_predictions(tmp_path: Path) -> None:
    runner().run(data(), 1, tmp_path / "a")
    runner().run(data(), 1, tmp_path / "b")
    first = pl.read_parquet(tmp_path / "a" / "fold_1" / PREDICTIONS_FILE_NAME)
    second = pl.read_parquet(tmp_path / "b" / "fold_1" / PREDICTIONS_FILE_NAME)
    assert first.equals(second)


def test_the_checkpoint_holds_the_weights_the_predictions_came_from(tmp_path: Path) -> None:
    runner().run(data(), 1, tmp_path)
    restored = RuleConditionedClassifier(
        EncoderSource()().module, HIDDEN_SIZE, models_settings(), CPU, torch.float32
    )
    CheckpointStore().load(restored, tmp_path / "fold_1" / CHECKPOINT_FILE_NAME)
    assert all(parameter.dtype == torch.float32 for parameter in restored.parameters())


def test_the_flat_baseline_runs_the_same_cycle_and_cites_no_rule(tmp_path: Path) -> None:
    report = runner(ModelKind.FLAT).run(data(), 1, tmp_path)
    frame = pl.read_parquet(tmp_path / "fold_1" / PREDICTIONS_FILE_NAME)
    assert report.kind is ModelKind.FLAT
    assert frame["pred_rule"].null_count() == frame.height
    parse_frame(frame)


def test_an_unknown_fold_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(TrainingDataError, match="fold 9"):
        runner().run(data(), 9, tmp_path)


def test_a_fold_without_test_rows_is_an_error(tmp_path: Path) -> None:
    study = data()
    without_test = TrainingData(
        rulesets=study.rulesets,
        examples=tuple(item for item in study.examples if item.fold != 1 or item.role == "train"),
    )
    with pytest.raises(TrainingDataError, match="no test rows"):
        runner().run(without_test, 1, tmp_path)


def test_a_fold_with_too_few_validation_rows_is_refused_before_it_trains(tmp_path: Path) -> None:
    source = EncoderSource()
    picky = TrainingSettings.model_validate(
        {**training().model_dump(), "min_calibration_rows": 10_000}
    )
    strict = FoldRunner(
        RunSettings(training=picky, models=models_settings(), seed=7),
        InputBuilder(tiny_tokenizer(), models_settings().layout),
        source,
        CPU,
        ModelKind.RULE_CONDITIONED,
    )
    with pytest.raises(CalibrationError, match="min_calibration_rows"):
        strict.run(data(), 1, tmp_path)
    assert source.calls == 0
    assert not (tmp_path / "fold_1").exists()


def test_the_calibration_file_records_whether_the_fit_ended_on_a_bound(tmp_path: Path) -> None:
    report = runner().run(data(), 1, tmp_path)
    saved = json.loads((tmp_path / "fold_1" / CALIBRATION_FILE_NAME).read_text(encoding="utf-8"))
    assert saved["at_bound"] is report.calibration.at_bound
    assert isinstance(saved["at_bound"], bool)


def test_the_temperature_is_fitted_with_the_joint_offsets_of_the_validation_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[torch.Tensor | None] = []
    real_fit = TemperatureScaler.fit

    def spy(
        self: TemperatureScaler,
        logits: torch.Tensor,
        targets: torch.Tensor,
        weights: torch.Tensor | None = None,
        joint_offsets: torch.Tensor | None = None,
    ) -> Calibration:
        seen.append(joint_offsets)
        return real_fit(self, logits, targets, weights, joint_offsets)

    monkeypatch.setattr(TemperatureScaler, "fit", spy)
    report = runner().run(data(), 1, tmp_path)
    (offsets,) = seen
    assert offsets is not None
    assert offsets.shape == (report.n_validation, 4)
    assert torch.isfinite(offsets).all()
