from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from banhammer.core.constants import Verdict
from banhammer.models.batching import LengthGroupedBatcher
from banhammer.models.errors import CheckpointError, InvalidBatchError
from banhammer.models.guard_batching import LeftPaddingCollator
from banhammer.models.guard_loss import AnswerLoss
from banhammer.models.guard_settings import GuardTrainingSettings, LoraSettings
from banhammer.models.guard_trainer import GuardRun, GuardTrainer, GuardTrainingExample
from banhammer.models.settings import BatchingSettings
from banhammer.models.training_metrics import DvcLiveMetrics
from banhammer.models.wall_clock import WallClock
from guard_tiny import EOT_ID, tiny_llama
from models_guard import builder, training_example

peft = pytest.importorskip("peft")

from safetensors.torch import load_file, save_file  # noqa: E402

from banhammer.models.guard_adapter import AdapterStore, attach_lora  # noqa: E402

CPU = torch.device("cpu")
LORA = LoraSettings(rank=4, alpha=8, dropout=0.0, target_modules=("q_proj", "v_proj"))


def settings(**changes: object) -> GuardTrainingSettings:
    values: dict[str, object] = {
        "learning_rate": 0.02,
        "weight_decay": 0.0,
        "warmup_steps": 0,
        "max_grad_norm": 1.0,
        "max_epochs": 3,
        "accumulation_batches": 2,
        "patience": 5,
        "min_delta": 0.0,
        "gradient_checkpointing": False,
    }
    return GuardTrainingSettings.model_validate(values | changes)


def trainer(**changes: object) -> GuardTrainer:
    return GuardTrainer(
        settings(**changes),
        LengthGroupedBatcher(BatchingSettings(max_rows=2, chunk_factor=2)),
        LeftPaddingCollator(EOT_ID),
        CPU,
        torch.float32,
    )


def dataset() -> list[GuardTrainingExample]:
    guard = builder()
    return [
        training_example(guard, Verdict.V0, 0),
        training_example(guard, Verdict.V1, 1),
        training_example(guard, Verdict.V2, 3),
        training_example(guard, Verdict.V0, 0),
        training_example(guard, Verdict.V1, 2),
        training_example(guard, Verdict.V3, 2),
    ]


def test_the_loss_on_the_kept_positions_is_the_loss_on_the_answer_tokens_of_all_positions() -> None:
    model = tiny_llama()
    rows = dataset()[:3]
    batch = LeftPaddingCollator(EOT_ID).collate(
        [row.with_context for row in rows], [row.answer_length for row in rows], [1.0, 2.0, 3.0]
    )
    with torch.no_grad():
        kept = model(
            input_ids=batch.input_ids,
            attention_mask=batch.attention_mask,
            position_ids=batch.position_ids,
            logits_to_keep=batch.keep,
        ).logits
        full = model(
            input_ids=batch.input_ids,
            attention_mask=batch.attention_mask,
            position_ids=batch.position_ids,
        ).logits
    expected = []
    for row, item in enumerate(rows):
        length = item.answer_length
        answer_logits = full[row, -length - 1 : -1]
        answer = batch.input_ids[row, -length:]
        expected.append(F.cross_entropy(answer_logits, answer, reduction="sum"))
    weights = torch.tensor([1.0, 2.0, 3.0])
    manual = (torch.stack(expected) * weights).sum() / weights.sum()
    assert torch.allclose(AnswerLoss()(kept, batch), manual, atol=1e-5)
    assert kept.shape[1] == batch.keep < full.shape[1]


def test_the_loss_refuses_a_batch_without_targets_or_logits_of_the_wrong_length() -> None:
    batch = LeftPaddingCollator(EOT_ID).collate([[1, 2, 3]])
    with pytest.raises(InvalidBatchError):
        AnswerLoss()(torch.zeros(1, 1, 5), batch)
    labelled = LeftPaddingCollator(EOT_ID).collate([[1, 2, 3]], [2], [1.0])
    with pytest.raises(InvalidBatchError):
        AnswerLoss()(torch.zeros(1, 2, 5), labelled)


def test_only_the_adapter_trains_and_it_survives_a_round_trip_through_safetensors(
    tmp_path: Path,
) -> None:
    model = attach_lora(tiny_llama(), LORA)
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert trainable
    assert all("lora_" in name for name in trainable)
    store = AdapterStore(tmp_path / "adapter")
    store.save(model)
    assert store.weights_path.is_file()
    saved = {name: model.state_dict()[name].clone() for name in trainable}
    with torch.no_grad():
        for name in trainable:
            model.state_dict()[name].add_(1.0)
    store.load(model)
    assert all(torch.equal(model.state_dict()[name], saved[name]) for name in trainable)


def test_an_adapter_file_missing_a_lora_tensor_is_refused(tmp_path: Path) -> None:
    model = attach_lora(tiny_llama(), LORA)
    store = AdapterStore(tmp_path / "adapter")
    store.save(model)
    weights = load_file(str(store.weights_path))
    dropped = sorted(weights)[0]
    save_file(
        {name: tensor for name, tensor in weights.items() if name != dropped},
        str(store.weights_path),
    )
    with pytest.raises(CheckpointError, match="missing"):
        store.load(attach_lora(tiny_llama(), LORA))


def test_a_model_that_is_not_a_peft_model_cannot_be_saved(tmp_path: Path) -> None:
    with pytest.raises(CheckpointError):
        AdapterStore(tmp_path / "adapter").save(tiny_llama())
    with pytest.raises(CheckpointError):
        AdapterStore(tmp_path / "adapter").load(attach_lora(tiny_llama(), LORA))


def run_for(
    tmp_path: Path, scores: list[float], training_seconds: float = 1e9
) -> tuple[GuardRun, list[dict[str, torch.Tensor]]]:
    snapshots: list[dict[str, torch.Tensor]] = []
    calls = iter(scores)

    def score(model: torch.nn.Module) -> float:
        snapshots.append(
            {
                name: parameter.detach().clone()
                for name, parameter in model.named_parameters()
                if parameter.requires_grad
            }
        )
        return next(calls)

    return (
        GuardRun(
            score=score,
            adapters=AdapterStore(tmp_path / "adapter"),
            metrics=None,  # type: ignore[arg-type]
            rng=np.random.default_rng(0),
            clock=WallClock(1e9, training_seconds),
            context_dropout=0.0,
        ),
        snapshots,
    )


def train(tmp_path: Path, scores: list[float], **changes: object):
    seconds = float(changes.pop("training_seconds", 1e9))  # type: ignore[arg-type]
    model = attach_lora(tiny_llama(), LORA)
    run, snapshots = run_for(tmp_path, scores, seconds)
    with DvcLiveMetrics(tmp_path / "live") as metrics:
        outcome = trainer(**changes).train(
            model, dataset(), GuardRun(**{**run.__dict__, "metrics": metrics})
        )
    return model, outcome, snapshots


def test_training_lowers_the_answer_loss_and_logs_each_epoch(tmp_path: Path) -> None:
    _, outcome, _ = train(tmp_path, [0.1, 0.2, 0.3], max_epochs=3)
    losses = [epoch.train_loss for epoch in outcome.epochs]
    assert losses[-1] < losses[0]
    assert [epoch.optimizer_steps for epoch in outcome.epochs] == [2, 2, 2]
    assert outcome.best_epoch == 3
    assert not outcome.timed_out
    assert (tmp_path / "live" / "metrics.json").is_file()


def test_the_adapter_of_the_best_epoch_is_restored_when_patience_runs_out(tmp_path: Path) -> None:
    model, outcome, snapshots = train(tmp_path, [0.1, 0.5, 0.3], max_epochs=5, patience=1)
    assert outcome.best_epoch == 2
    assert outcome.stopped_early
    assert len(outcome.epochs) == 3
    for name, saved in snapshots[1].items():
        assert torch.equal(model.get_parameter(name), saved), name


def test_the_clock_ends_training_in_a_partial_epoch_that_is_scored_and_saved(
    tmp_path: Path,
) -> None:
    model, outcome, snapshots = train(
        tmp_path, [0.4], max_epochs=5, training_seconds=0.0, accumulation_batches=1
    )
    assert outcome.timed_out
    assert len(outcome.epochs) == 1
    assert outcome.epochs[0].partial
    assert outcome.epochs[0].optimizer_steps == 1
    assert (tmp_path / "adapter" / "adapter_model.safetensors").is_file()
    for name, saved in snapshots[0].items():
        assert torch.equal(model.get_parameter(name), saved), name
