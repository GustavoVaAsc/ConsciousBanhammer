import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

from banhammer.models.autocast_loss import AutocastedLoss
from banhammer.models.baseline import FlatBaseline
from banhammer.models.checkpoints import CheckpointStore
from banhammer.models.classifier import RuleConditionedClassifier
from banhammer.models.errors import CheckpointError
from banhammer.models.training_metrics import DvcLiveMetrics
from banhammer.models.training_outcome import EpochRecord
from models_tiny import HIDDEN_SIZE, models_settings, tiny_encoder
from models_training import labelled_batch

CPU = torch.device("cpu")


def classifier(seed: int = 0) -> RuleConditionedClassifier:
    torch.manual_seed(seed)
    return RuleConditionedClassifier(
        tiny_encoder(), HIDDEN_SIZE, models_settings(), CPU, torch.float32
    )


def baseline() -> FlatBaseline:
    torch.manual_seed(0)
    return FlatBaseline(tiny_encoder(), HIDDEN_SIZE, models_settings(), CPU, torch.float32)


def test_the_forward_pass_runs_in_the_autocast_dtype_and_the_loss_in_float32() -> None:
    model = classifier()
    seen: list[torch.dtype] = []
    model.violation_head.register_forward_hook(lambda _m, _i, output: seen.append(output.dtype))
    breakdown = AutocastedLoss(CPU, torch.bfloat16)(model, labelled_batch())
    assert seen == [torch.bfloat16]
    assert breakdown.total.dtype == torch.float32
    assert torch.isfinite(breakdown.total)
    assert all(parameter.dtype == torch.float32 for parameter in model.parameters())


def test_the_loss_has_a_float32_gradient_for_the_master_weights() -> None:
    model = classifier()
    AutocastedLoss(CPU, torch.bfloat16)(model, labelled_batch()).total.backward()
    assert model.verdict_head.weight.grad is not None
    assert model.verdict_head.weight.grad.dtype == torch.float32


def test_the_flat_baseline_has_the_same_loss_entry_point() -> None:
    breakdown = AutocastedLoss(CPU, torch.bfloat16)(baseline(), labelled_batch(flat=True))
    assert torch.isfinite(breakdown.total)


def test_a_checkpoint_is_a_safetensors_file_with_every_parameter(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.safetensors"
    CheckpointStore().save(classifier(), path)
    with safe_open(path, framework="pt") as stored:
        names = set(stored.keys())
    assert "objective.severity.bias" in names
    assert "verdict_head.weight" in names
    assert any(name.startswith("encoder.encoder.") for name in names)


def test_loading_a_checkpoint_restores_the_weights(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.safetensors"
    store = CheckpointStore()
    saved = classifier(seed=1)
    store.save(saved, path)
    other = classifier(seed=2)
    assert not torch.equal(other.verdict_head.weight, saved.verdict_head.weight)
    store.load(other, path)
    for (name, expected), (_, actual) in zip(
        saved.state_dict().items(), other.state_dict().items(), strict=True
    ):
        assert torch.equal(expected, actual), name


def test_a_second_save_replaces_the_first(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.safetensors"
    store = CheckpointStore()
    store.save(classifier(seed=1), path)
    store.save(classifier(seed=2), path)
    restored = classifier(seed=3)
    store.load(restored, path)
    assert torch.equal(restored.verdict_head.weight, classifier(seed=2).verdict_head.weight)
    assert [item.name for item in tmp_path.iterdir()] == ["checkpoint.safetensors"]


def test_a_missing_checkpoint_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(CheckpointError, match="cannot be read"):
        CheckpointStore().load(classifier(), tmp_path / "checkpoint.safetensors")


def test_a_checkpoint_of_another_model_does_not_load(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.safetensors"
    CheckpointStore().save(baseline(), path)
    with pytest.raises(CheckpointError, match="does not fit"):
        CheckpointStore().load(classifier(), path)


def test_a_file_that_is_not_safetensors_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.safetensors"
    path.write_bytes(b"not a checkpoint")
    with pytest.raises(CheckpointError, match="not a valid"):
        CheckpointStore().load(classifier(), path)


def epoch(number: int, qwk: float | None) -> EpochRecord:
    return EpochRecord(
        epoch=number,
        train_loss=1.0 / number,
        violation_loss=0.1,
        severity_loss=0.2,
        verdict_loss=0.3,
        validation_qwk=qwk,
        learning_rate=1e-5,
    )


def test_the_metrics_of_each_epoch_go_to_dvclive_files(tmp_path: Path) -> None:
    with DvcLiveMetrics(tmp_path / "live") as metrics:
        metrics.log_epoch(epoch(1, 0.2))
        metrics.log_epoch(epoch(2, None))
        metrics.log_summary({"best_validation_qwk": 0.2, "temperature": 1.5})
    summary = json.loads((tmp_path / "live" / "metrics.json").read_text(encoding="utf-8"))
    assert summary["best_validation_qwk"] == 0.2
    assert summary["temperature"] == 1.5
    assert summary["train"]["loss"] == 0.5
    assert (tmp_path / "live" / "plots" / "metrics" / "train" / "loss.tsv").exists()


def test_an_undefined_validation_score_is_not_logged(tmp_path: Path) -> None:
    with DvcLiveMetrics(tmp_path / "live") as metrics:
        metrics.log_epoch(epoch(1, None))
    plots = tmp_path / "live" / "plots" / "metrics" / "validation"
    assert not plots.exists()
