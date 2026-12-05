from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
import yaml

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.core.errors import ModelSnapshotError
from banhammer.evaluation import parse_frame
from banhammer.models import fold_main, synthetic_cycle
from banhammer.models.constants import (
    ALL_DATA_REPORT_FILE_NAME,
    CALIBRATION_FILE_NAME,
    CHECKPOINT_FILE_NAME,
    FOLD_REPORT_FILE_NAME,
    PREDICTIONS_FILE_NAME,
    ModelKind,
)
from banhammer.models.encoder_loader import EncoderLoader
from banhammer.models.errors import EncoderSlugCollisionError, UnknownEncoderError
from banhammer.models.synthetic_training_data import SyntheticSpec, SyntheticTrainingData
from banhammer.models.training_store import TrainingDataStore
from models_tiny import WORD_COUNT, tiny_encoder, tiny_tokenizer, word

CPU = torch.device("cpu")
REPOSITORY = Path(__file__).resolve().parents[2]
PARAMS = yaml.safe_load((REPOSITORY / PARAMS_FILE_NAME).read_text(encoding="utf-8"))
SMALL = {"max_epochs": 2, "patience": 2, "learning_rate": 0.003, "warmup_steps": 0}


def write_params(directory: Path, **training: object) -> None:
    params = {**PARAMS, "training": {**PARAMS["training"], **SMALL, **training}}
    (directory / PARAMS_FILE_NAME).write_text(yaml.safe_dump(params), encoding="utf-8")


def test_the_synthetic_cycle_reads_exactly_the_sections_it_declares() -> None:
    keys = synthetic_cycle.Params.read_keys()
    assert {key.split(".")[0] for key in keys} == {"core", "models", "training"}
    assert "training.calibration.max_iterations" in keys


def test_the_synthetic_cycle_trains_calibrates_and_predicts_one_fold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_params(tmp_path)
    monkeypatch.chdir(tmp_path)
    report = synthetic_cycle.main(["--output-dir", str(tmp_path / "out")])
    fold = tmp_path / "out" / "fold_1"
    for name in (
        CHECKPOINT_FILE_NAME,
        PREDICTIONS_FILE_NAME,
        CALIBRATION_FILE_NAME,
        FOLD_REPORT_FILE_NAME,
        "metrics.json",
    ):
        assert (fold / name).is_file(), name
    assert parse_frame(pl.read_parquet(fold / PREDICTIONS_FILE_NAME)).size == report.n_test
    assert report.kind is ModelKind.RULE_CONDITIONED


def test_the_synthetic_cycle_overrides_the_learning_rate_and_the_epoch_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_params(tmp_path, max_epochs=5, patience=5)
    monkeypatch.chdir(tmp_path)
    report = synthetic_cycle.main(
        ["--output-dir", str(tmp_path / "out"), "--max-epochs", "1", "--learning-rate", "0.01"]
    )
    assert len(report.outcome.epochs) == 1
    assert report.outcome.epochs[0].learning_rate == pytest.approx(0.01)


def test_the_synthetic_cycle_trains_the_flat_baseline_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_params(tmp_path)
    monkeypatch.chdir(tmp_path)
    report = synthetic_cycle.main(["--output-dir", str(tmp_path / "out"), "--kind", "flat"])
    assert report.kind is ModelKind.FLAT


def test_the_fold_entry_point_reads_exactly_the_sections_it_declares() -> None:
    keys = fold_main.Params.read_keys()
    assert {key.split(".")[0] for key in keys} == {"core", "models", "benchmark", "training"}


def prepare_fold_run(directory: Path) -> Path:
    snapshot = directory / "snapshot"
    tiny_encoder().save_pretrained(snapshot, safe_serialization=True)
    tiny_tokenizer().save_pretrained(snapshot)
    vocabulary = tuple(word(index) for index in range(WORD_COUNT))
    data = SyntheticTrainingData(vocabulary, np.random.default_rng(0)).build(
        SyntheticSpec(n_rulesets=6, messages_per_ruleset=30)
    )
    TrainingDataStore().write(data, directory / "data")
    benchmark = {
        **PARAMS["benchmark"],
        "converted_dir": "converted",
        "encoders": [{"model": "org/tiny", "revision": "b" * 40, "attention": "sdpa"}],
    }
    params = {
        **PARAMS,
        "benchmark": benchmark,
        "training": {
            **PARAMS["training"],
            **SMALL,
            "min_calibration_rows": 1,
            "data_dir": str(directory / "data"),
            "output_dir": str(directory / "runs"),
            "validation": {"ruleset_share": 0.34, "channel_share": 0.34},
        },
    }
    (directory / PARAMS_FILE_NAME).write_text(yaml.safe_dump(params), encoding="utf-8")
    return snapshot


def test_the_fold_entry_point_trains_a_listed_encoder_on_a_fold_of_the_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = prepare_fold_run(tmp_path)
    monkeypatch.setattr(
        "banhammer.models.encoder_loader.download_snapshot", lambda _model, _revision: snapshot
    )
    monkeypatch.setattr("banhammer.models.fold_main.seed_and_select_device", lambda _s: CPU)
    monkeypatch.chdir(tmp_path)
    report = fold_main.main(["org/tiny", "--fold", "2"])
    fold = tmp_path / "runs" / "org--tiny" / "rule_conditioned" / "fold_2"
    assert report.fold == 2
    assert parse_frame(pl.read_parquet(fold / PREDICTIONS_FILE_NAME)).size == report.n_test
    assert (fold / CHECKPOINT_FILE_NAME).is_file()


def test_the_fold_entry_point_refuses_an_encoder_that_is_not_listed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepare_fold_run(tmp_path)
    monkeypatch.setattr("banhammer.models.fold_main.seed_and_select_device", lambda _s: CPU)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(UnknownEncoderError, match="org/other"):
        fold_main.main(["org/other", "--fold", "1"])


def test_a_snapshot_with_a_pickle_gives_no_tokenizer(tmp_path: Path) -> None:
    snapshot = tmp_path / "snapshot"
    tiny_tokenizer().save_pretrained(snapshot)
    (snapshot / "pytorch_model.bin").write_bytes(b"not read")
    with pytest.raises(ModelSnapshotError, match="allowed patterns"):
        EncoderLoader.load_tokenizer(snapshot)


def test_a_clean_snapshot_gives_its_fast_tokenizer(tmp_path: Path) -> None:
    snapshot = tmp_path / "snapshot"
    tiny_tokenizer().save_pretrained(snapshot)
    assert EncoderLoader.load_tokenizer(snapshot).is_fast


def test_the_fold_entry_point_refuses_two_encoders_with_one_output_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepare_fold_run(tmp_path)
    params = yaml.safe_load((tmp_path / PARAMS_FILE_NAME).read_text(encoding="utf-8"))
    twin = {"model": "org--tiny", "revision": "c" * 40, "attention": "sdpa"}
    params["benchmark"]["encoders"].append(twin)
    (tmp_path / PARAMS_FILE_NAME).write_text(yaml.safe_dump(params), encoding="utf-8")
    monkeypatch.setattr("banhammer.models.fold_main.seed_and_select_device", lambda _s: CPU)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(EncoderSlugCollisionError):
        fold_main.main(["org/tiny", "--fold", "1"])
    assert not (tmp_path / "runs").exists()


def test_the_fold_entry_point_trains_on_all_the_data_and_records_what_it_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = prepare_fold_run(tmp_path)
    monkeypatch.setattr(
        "banhammer.models.encoder_loader.download_snapshot", lambda _model, _revision: snapshot
    )
    monkeypatch.setattr("banhammer.models.fold_main.seed_and_select_device", lambda _s: CPU)
    monkeypatch.chdir(tmp_path)
    report = fold_main.main(["org/tiny", "--all-data"])
    directory = tmp_path / "runs" / "org--tiny" / "rule_conditioned" / "all"
    assert (directory / CHECKPOINT_FILE_NAME).is_file()
    assert (directory / ALL_DATA_REPORT_FILE_NAME).is_file()
    assert not (directory / PREDICTIONS_FILE_NAME).exists()
    assert report.base_model == "org/tiny"
    assert report.base_revision == "b" * 40
    assert report.training_data == TrainingDataStore().read_with_digest(tmp_path / "data")[1]


def test_the_fold_entry_point_refuses_a_fold_together_with_all_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepare_fold_run(tmp_path)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        fold_main.main(["org/tiny", "--fold", "1", "--all-data"])
    with pytest.raises(SystemExit):
        fold_main.main(["org/tiny"])
    assert not (tmp_path / "runs").exists()
