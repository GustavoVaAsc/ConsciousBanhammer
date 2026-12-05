import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
import yaml

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.evaluation import parse_frame, pool_folds
from banhammer.models.all_data_report import AllDataProvenance, AllDataReport
from banhammer.models.checkpoints import CheckpointStore
from banhammer.models.classifier import RuleConditionedClassifier
from banhammer.models.constants import (
    ALL_DATA_REPORT_FILE_NAME,
    CALIBRATION_FILE_NAME,
    CHECKPOINT_FILE_NAME,
    ENVIRONMENT_FILE_NAME,
    FOLD_REPORT_FILE_NAME,
    PREDICTIONS_FILE_NAME,
    RUN_LOG_FILE_NAME,
    STEPS_DIRECTORY_NAME,
    TIMING_FILE_NAME,
    TRUNCATED_PAIRS_FILE_NAME,
    ModelKind,
)
from banhammer.models.errors import CalibrationError, TrainingDataError
from banhammer.models.example_encoder import ExampleEncoder
from banhammer.models.fold_runner import FoldReport, FoldRunner, RunSettings
from banhammer.models.input_builder import InputBuilder
from banhammer.models.loaded_encoder import LoadedEncoder
from banhammer.models.run_record import EnvironmentCollector, RunRecord, RunTiming
from banhammer.models.settings import InputLayoutSettings, TrainingSettings
from banhammer.models.synthetic_training_data import SyntheticSpec, SyntheticTrainingData
from banhammer.models.temperature import Calibration, TemperatureScaler
from banhammer.models.training_records import TrainingData
from banhammer.models.training_store import TrainingDataDigest
from banhammer.models.truncated_pairs import TruncatedPairs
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
            "validation": {"ruleset_share": 0.34},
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


def test_the_temperature_is_fitted_with_the_severity_scores_of_the_validation_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[torch.Tensor | None] = []
    real_fit = TemperatureScaler.fit

    def spy(
        self: TemperatureScaler,
        logits: torch.Tensor,
        targets: torch.Tensor,
        weights: torch.Tensor | None = None,
        severity_log_probabilities: torch.Tensor | None = None,
    ) -> Calibration:
        seen.append(severity_log_probabilities)
        return real_fit(self, logits, targets, weights, severity_log_probabilities)

    monkeypatch.setattr(TemperatureScaler, "fit", spy)
    report = runner().run(data(), 1, tmp_path)
    (severity,) = seen
    assert severity is not None
    assert severity.shape == (report.n_validation, 4)
    assert torch.isfinite(severity).all()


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
        kind="rule_conditioned",
        base_model="org/tiny",
        base_revision="b" * 40,
        format_version="cross-encoder-input-v1",
        training_data=TrainingDataDigest(rulesets_sha256="a" * 64, examples_sha256="c" * 64),
        seed=7,
    )


def test_the_all_data_run_writes_the_model_calibration_and_report_but_no_predictions(
    tmp_path: Path,
) -> None:
    study = data()
    report = runner().run_all_data(study, tmp_path, provenance())
    directory = tmp_path / "all"
    for name in (CHECKPOINT_FILE_NAME, CALIBRATION_FILE_NAME, ALL_DATA_REPORT_FILE_NAME):
        assert (directory / name).is_file(), name
    assert (directory / "metrics.json").is_file()
    assert not (directory / PREDICTIONS_FILE_NAME).exists()
    assert not (directory / FOLD_REPORT_FILE_NAME).exists()
    written = AllDataReport.model_validate_json(
        (directory / ALL_DATA_REPORT_FILE_NAME).read_text(encoding="utf-8")
    )
    assert written == report


def test_the_all_data_run_trains_on_each_unique_pair_once_and_records_its_provenance(
    tmp_path: Path,
) -> None:
    study = data()
    report = runner().run_all_data(study, tmp_path, provenance())
    unique = {item.pair_id for item in study.examples}
    sizes = report.sizes
    assert sizes.n_pairs == len(unique)
    assert sizes.n_train + sizes.n_validation + sizes.n_dropped_by_inner_split == len(unique)
    assert sizes.n_validation > 0
    assert report.base_revision == "b" * 40
    assert report.format_version == "cross-encoder-input-v1"
    assert report.training_data.examples_sha256 == "c" * 64


def test_the_flat_baseline_trains_on_all_the_data_too(tmp_path: Path) -> None:
    report = runner(ModelKind.FLAT).run_all_data(data(), tmp_path, provenance())
    assert report.outcome.best_epoch >= 1


def narrow_runner(kind: ModelKind = ModelKind.RULE_CONDITIONED) -> FoldRunner:
    narrow = models_settings().model_copy(
        update={"layout": InputLayoutSettings(max_length=12, context_max_tokens=2)}
    )
    return FoldRunner(
        RunSettings(training=training(), models=narrow, seed=7),
        InputBuilder(tiny_tokenizer(), narrow.layout),
        EncoderSource(),
        CPU,
        kind,
    )


def test_the_rows_the_window_cut_are_listed_by_pair_id_and_agree_with_the_encoder(
    tmp_path: Path,
) -> None:
    study = data()
    narrow_runner().run(study, 1, tmp_path)
    listed = TruncatedPairs.model_validate_json(
        (tmp_path / "fold_1" / TRUNCATED_PAIRS_FILE_NAME).read_text(encoding="utf-8")
    )
    assert listed.pairs
    layout = InputLayoutSettings(max_length=12, context_max_tokens=2)
    encoder = ExampleEncoder(
        InputBuilder(tiny_tokenizer(), layout), study.fold(1).rulesets, flat=False
    )
    by_id = {item.pair_id: item for item in study.examples}
    for pair in listed.pairs:
        cuts = encoder.cuts(by_id[pair.pair_id])
        assert (cuts.message_cut, cuts.parent_cut) == (pair.message_cut, pair.parent_cut)
        assert pair.role in {"train", "validation", "test"}


def test_the_flat_baseline_lists_only_message_cuts(tmp_path: Path) -> None:
    narrow_runner(ModelKind.FLAT).run(data(), 1, tmp_path)
    listed = TruncatedPairs.model_validate_json(
        (tmp_path / "fold_1" / TRUNCATED_PAIRS_FILE_NAME).read_text(encoding="utf-8")
    )
    assert not any(pair.parent_cut for pair in listed.pairs)


def test_a_run_keeps_its_log_timing_environment_and_step_metrics(tmp_path: Path) -> None:
    record = RunRecord(
        environment=EnvironmentCollector(tmp_path).collect(
            "org/tiny",
            "b" * 40,
            TrainingDataDigest(rulesets_sha256="a" * 64, examples_sha256="c" * 64),
            7,
        ),
        price_per_hour=0.5,
    )
    settings = RunSettings(training=training(), models=models_settings(), seed=7, record=record)
    FoldRunner(
        settings,
        InputBuilder(tiny_tokenizer(), models_settings().layout),
        EncoderSource(),
        CPU,
        ModelKind.RULE_CONDITIONED,
    ).run(data(), 1, tmp_path)
    fold = tmp_path / "fold_1"
    assert "fold 1:" in (fold / RUN_LOG_FILE_NAME).read_text(encoding="utf-8")
    timing = RunTiming.model_validate_json((fold / TIMING_FILE_NAME).read_text(encoding="utf-8"))
    assert {"setup", "train", "calibrate", "score"} <= set(timing.phases)
    assert timing.estimated_cost_usd == pytest.approx(0.5 * timing.total_seconds / 3600.0)
    assert json.loads((fold / ENVIRONMENT_FILE_NAME).read_text(encoding="utf-8"))["seed"] == 7
    steps = fold / STEPS_DIRECTORY_NAME / "plots" / "metrics"
    assert (steps / "train" / "step_loss.tsv").is_file()
    assert (steps / "learning_rate.tsv").is_file()
    assert (fold / "plots" / "metrics" / "validation" / "qwk.tsv").is_file()


def test_no_file_of_a_run_holds_message_text(tmp_path: Path) -> None:
    study = data()
    runner().run(study, 1, tmp_path)
    texts = {item.message.text for item in study.examples}
    texts |= {item.message.parent for item in study.examples if item.message.parent}
    for path in (tmp_path / "fold_1").rglob("*"):
        if path.suffix in {".log", ".json", ".tsv", ".yaml"}:
            content = path.read_text(encoding="utf-8")
            assert not any(text in content for text in texts), path.name
