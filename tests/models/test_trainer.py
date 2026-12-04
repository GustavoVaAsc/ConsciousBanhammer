import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from banhammer.core.constants import PARAMS_FILE_NAME, Verdict
from banhammer.models.baseline import FlatBaseline
from banhammer.models.batching import LengthGroupedBatcher, PaddingCollator
from banhammer.models.checkpoints import CheckpointStore
from banhammer.models.classifier import RuleConditionedClassifier
from banhammer.models.epoch_batches import EpochBatches
from banhammer.models.errors import NonFiniteLossError
from banhammer.models.example_encoder import EncodedExample, ExampleEncoder
from banhammer.models.input_builder import InputBuilder
from banhammer.models.joint_decoder import JointDecoder
from banhammer.models.scoring import ScoreCollector
from banhammer.models.settings import BatchingSettings, TrainingSettings
from banhammer.models.trainable_model import TrainableModel
from banhammer.models.trainer import FoldTrainer
from banhammer.models.training_metrics import DvcLiveMetrics
from banhammer.models.training_outcome import TrainingOutcome
from banhammer.models.validation_evaluator import ValidationEvaluator
from models_tiny import HIDDEN_SIZE, PAD_ID, models_settings, sentence, tiny_encoder, tiny_tokenizer
from models_training import example, ruleset

CPU = torch.device("cpu")
REPOSITORY = Path(__file__).resolve().parents[2]
PARAMS = yaml.safe_load((REPOSITORY / PARAMS_FILE_NAME).read_text(encoding="utf-8"))
BASE_RATE = 0.003
WARMUP = 1000
REAL_CLIP = torch.nn.utils.clip_grad_norm_


def settings(**changes: object) -> TrainingSettings:
    values = {
        **PARAMS["training"],
        "learning_rate": BASE_RATE,
        "warmup_steps": 0,
        "max_epochs": 4,
        "patience": 4,
        "accumulation_batches": 1,
        "context_dropout": 0.0,
        **changes,
    }
    return TrainingSettings.model_validate(values)


def encoder(*, flat: bool = False, rule_count: int = 3) -> ExampleEncoder:
    return ExampleEncoder(
        InputBuilder(tiny_tokenizer(), models_settings().layout),
        {"r1": ruleset("r1", rule_count=rule_count)},
        flat=flat,
    )


def examples(count: int = 24, *, flat: bool = False) -> list[EncodedExample]:
    pool = [
        example(f"p{index}", verdict=Verdict.V0, severity=0, words=(30 + index % 7, 40))
        if index % 2
        else example(
            f"p{index}",
            verdict=Verdict.V1,
            severity=1,
            rule_ids=("r1-0",),
            words=(1, 20 + index % 7),
        )
        for index in range(count)
    ]
    return [encoder(flat=flat).encode(item) for item in pool]


def epoch_batches(max_rows: int = 6, dropout: float = 0.0) -> EpochBatches:
    return EpochBatches(
        LengthGroupedBatcher(BatchingSettings(max_rows=max_rows, chunk_factor=2)),
        PaddingCollator(PAD_ID),
        dropout,
    )


def model(seed: int = 0) -> RuleConditionedClassifier:
    torch.manual_seed(seed)
    return RuleConditionedClassifier(
        tiny_encoder(), HIDDEN_SIZE, models_settings(), CPU, torch.float32
    )


def evaluator(items: Sequence[EncodedExample]) -> ValidationEvaluator:
    collector = ScoreCollector(
        LengthGroupedBatcher(BatchingSettings(max_rows=8, chunk_factor=2)),
        PaddingCollator(PAD_ID),
        CPU,
        torch.bfloat16,
    )
    return ValidationEvaluator(collector, JointDecoder(), [item.with_context for item in items])


class ScriptedScores:
    def __init__(self, scores: Sequence[float]) -> None:
        self._scores = list(scores)
        self.calls = 0

    def score(self, _model: TrainableModel) -> float:
        value = self._scores[min(self.calls, len(self._scores) - 1)]
        self.calls += 1
        return value


def train(
    config: TrainingSettings,
    scores: Sequence[float],
    directory: Path,
    seed: int = 0,
    net: TrainableModel | None = None,
) -> tuple[TrainableModel, TrainingOutcome]:
    net = net or model()
    fold_trainer = FoldTrainer(
        config, CPU, epoch_batches(), CheckpointStore(), np.random.default_rng(seed)
    )
    with DvcLiveMetrics(directory / "live") as metrics:
        outcome = fold_trainer.train(
            net, examples(), ScriptedScores(scores), directory / "checkpoint.safetensors", metrics
        )
    return net, outcome


def same_weights(left: TrainableModel, right: TrainableModel) -> bool:
    return all(
        torch.equal(a, b)
        for (_, a), (_, b) in zip(
            left.state_dict().items(), right.state_dict().items(), strict=True
        )
    )


def test_every_example_is_in_exactly_one_batch_of_an_epoch() -> None:
    items = examples()
    batches = list(epoch_batches().epoch(items, np.random.default_rng(0)))
    assert sum(batch.message_count for batch in batches) == len(items)
    assert all(batch.input_ids.shape[0] <= 6 for batch in batches)
    assert all(batch.targets is not None for batch in batches)


def test_the_same_generator_state_gives_the_same_batches_and_the_next_epoch_differs() -> None:
    items = examples()
    first = [b.input_ids.tolist() for b in epoch_batches().epoch(items, np.random.default_rng(0))]
    again = [b.input_ids.tolist() for b in epoch_batches().epoch(items, np.random.default_rng(0))]
    rng = np.random.default_rng(0)
    list(epoch_batches().epoch(items, rng))
    later = [b.input_ids.tolist() for b in epoch_batches().epoch(items, rng)]
    assert first == again
    assert first != later


def test_the_context_dropout_leaves_the_parent_out_of_about_that_share() -> None:
    single = encoder(rule_count=1)
    items = [
        single.encode(example(f"p{index}", parent=sentence(1, 2, 3, 4))) for index in range(600)
    ]
    assert all(item.with_context is not item.without_context for item in items)
    (batch,) = epoch_batches(max_rows=10_000, dropout=0.3).epoch(items, np.random.default_rng(0))
    lengths = batch.attention_mask.sum(dim=1)
    shorter = float((lengths == lengths.min()).float().mean())
    assert shorter == pytest.approx(0.3, abs=0.06)


def test_no_dropout_keeps_every_parent() -> None:
    single = encoder(rule_count=1)
    items = [single.encode(example(f"p{index}", parent=sentence(1, 2, 3))) for index in range(50)]
    (batch,) = epoch_batches(max_rows=10_000, dropout=0.0).epoch(items, np.random.default_rng(0))
    assert len(set(batch.attention_mask.sum(dim=1).tolist())) == 1


def test_training_lowers_the_training_loss(tmp_path: Path) -> None:
    _, outcome = train(settings(max_epochs=6), [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], tmp_path)
    assert outcome.epochs[-1].train_loss < outcome.epochs[0].train_loss
    assert [record.epoch for record in outcome.epochs] == [1, 2, 3, 4, 5, 6]


def test_the_master_weights_stay_float32_under_bfloat16_autocast(tmp_path: Path) -> None:
    net, _ = train(settings(max_epochs=1), [0.1], tmp_path)
    assert all(parameter.dtype == torch.float32 for parameter in net.parameters())


def test_the_model_ends_as_its_best_epoch(tmp_path: Path) -> None:
    net, outcome = train(settings(max_epochs=4), [0.1, 0.5, 0.2, 0.3], tmp_path)
    assert outcome.best_epoch == 2
    assert outcome.best_validation_qwk == 0.5
    restored = model(seed=9)
    CheckpointStore().load(restored, tmp_path / "checkpoint.safetensors")
    assert same_weights(net, restored)
    after_one, _ = train(settings(max_epochs=1), [0.1], tmp_path / "one")
    after_two, _ = train(settings(max_epochs=2), [0.1, 0.5], tmp_path / "two")
    assert not same_weights(after_one, after_two)
    assert same_weights(after_two, net)


def test_training_stops_when_patience_runs_out(tmp_path: Path) -> None:
    _, outcome = train(settings(max_epochs=6, patience=2), [0.1, 0.5, 0.4, 0.3, 0.2, 0.1], tmp_path)
    assert outcome.stopped_early
    assert len(outcome.epochs) == 4
    assert outcome.best_epoch == 2


def test_training_never_runs_past_the_epoch_limit(tmp_path: Path) -> None:
    _, outcome = train(settings(max_epochs=3, patience=3), [0.1, 0.2, 0.3, 0.4], tmp_path)
    assert len(outcome.epochs) == 3
    assert not outcome.stopped_early


def test_a_run_whose_score_is_never_defined_still_keeps_a_checkpoint(tmp_path: Path) -> None:
    _, outcome = train(settings(max_epochs=2, patience=2), [math.nan], tmp_path)
    assert outcome.best_validation_qwk is None
    assert all(record.validation_qwk is None for record in outcome.epochs)
    assert (tmp_path / "checkpoint.safetensors").exists()


def optimizer_steps(outcome: TrainingOutcome) -> int:
    return round(outcome.epochs[0].learning_rate / BASE_RATE * WARMUP)


def test_the_learning_rate_warms_up_linearly_with_the_optimizer_steps(tmp_path: Path) -> None:
    batches = len(list(epoch_batches().epoch(examples(), np.random.default_rng(0))))
    _, warm = train(settings(max_epochs=1, warmup_steps=WARMUP), [0.1], tmp_path / "warm")
    _, flat = train(settings(max_epochs=1, warmup_steps=0), [0.1], tmp_path / "flat")
    assert flat.epochs[0].learning_rate == pytest.approx(BASE_RATE)
    assert optimizer_steps(warm) == batches


def test_gradient_accumulation_takes_one_optimizer_step_per_group_of_batches(
    tmp_path: Path,
) -> None:
    batches = len(list(epoch_batches().epoch(examples(), np.random.default_rng(0))))
    assert batches % 2 == 0
    _, double = train(
        settings(max_epochs=1, warmup_steps=WARMUP, accumulation_batches=2), [0.1], tmp_path / "2"
    )
    _, triple = train(
        settings(max_epochs=1, warmup_steps=WARMUP, accumulation_batches=3), [0.1], tmp_path / "3"
    )
    assert optimizer_steps(double) == batches // 2
    assert optimizer_steps(triple) == math.ceil(batches / 3)


def test_the_same_seed_trains_the_same_weights(tmp_path: Path) -> None:
    first, _ = train(settings(max_epochs=2), [0.1, 0.2], tmp_path / "a", seed=5)
    second, _ = train(settings(max_epochs=2), [0.1, 0.2], tmp_path / "b", seed=5)
    other, _ = train(settings(max_epochs=2), [0.1, 0.2], tmp_path / "c", seed=6)
    assert same_weights(first, second)
    assert not same_weights(first, other)


def test_a_non_finite_loss_stops_the_run(tmp_path: Path) -> None:
    broken = model()
    torch.nn.init.constant_(broken.verdict_head.weight, float("nan"))
    with pytest.raises(NonFiniteLossError, match="epoch 1"):
        train(settings(), [0.1], tmp_path, net=broken)


def test_the_metrics_of_the_run_reach_the_dvclive_directory(tmp_path: Path) -> None:
    train(settings(max_epochs=2), [0.1, 0.2], tmp_path)
    summary = json.loads((tmp_path / "live" / "metrics.json").read_text(encoding="utf-8"))
    assert summary["validation"]["qwk"] == 0.2
    assert "loss" in summary["train"]


def test_the_flat_baseline_trains_through_the_same_trainer(tmp_path: Path) -> None:
    torch.manual_seed(0)
    baseline = FlatBaseline(tiny_encoder(), HIDDEN_SIZE, models_settings(), CPU, torch.float32)
    fold_trainer = FoldTrainer(
        settings(max_epochs=4), CPU, epoch_batches(), CheckpointStore(), np.random.default_rng(0)
    )
    with DvcLiveMetrics(tmp_path / "live") as metrics:
        outcome = fold_trainer.train(
            baseline,
            examples(flat=True),
            ScriptedScores([0.1, 0.2, 0.3, 0.4]),
            tmp_path / "checkpoint.safetensors",
            metrics,
        )
    assert outcome.epochs[-1].train_loss < outcome.epochs[0].train_loss


def test_the_evaluator_scores_the_verdict_kappa_of_the_decoded_verdicts() -> None:
    items = examples(16)
    net = model()
    score = evaluator(items).score(net)
    assert math.isnan(score) or -1.0 <= score <= 1.0
    assert evaluator(items).score(net) == score


def test_training_stops_early_when_patience_runs_out_on_the_last_epoch(tmp_path: Path) -> None:
    _, outcome = train(settings(max_epochs=3, patience=2), [0.5, 0.1, 0.1], tmp_path)
    assert len(outcome.epochs) == 3
    assert outcome.stopped_early


def test_a_run_that_still_improves_on_the_last_epoch_did_not_stop_early(tmp_path: Path) -> None:
    _, outcome = train(settings(max_epochs=3, patience=2), [0.1, 0.2, 0.3], tmp_path)
    assert not outcome.stopped_early


def test_the_logged_rate_is_the_one_the_last_step_of_the_epoch_was_taken_at(
    tmp_path: Path,
) -> None:
    batches = len(list(epoch_batches().epoch(examples(), np.random.default_rng(0))))
    _, outcome = train(
        settings(max_epochs=2, warmup_steps=WARMUP, patience=2), [0.1, 0.2], tmp_path
    )
    first, second = (record.learning_rate for record in outcome.epochs)
    assert first == pytest.approx(BASE_RATE * batches / WARMUP)
    assert second == pytest.approx(BASE_RATE * 2 * batches / WARMUP)


def gradient_norms(
    monkeypatch: pytest.MonkeyPatch, accumulation_batches: int, tmp_path: Path
) -> list[float]:
    norms: list[float] = []

    def spy(parameters: object, max_norm: float) -> torch.Tensor:
        norm = REAL_CLIP(parameters, max_norm)  # type: ignore[arg-type]
        norms.append(float(norm))
        return norm

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", spy)
    fold_trainer = FoldTrainer(
        settings(max_epochs=1, accumulation_batches=accumulation_batches, max_grad_norm=1e9),
        CPU,
        epoch_batches(max_rows=10_000),
        CheckpointStore(),
        np.random.default_rng(0),
    )
    with DvcLiveMetrics(tmp_path / "live") as metrics:
        fold_trainer.train(
            model(),
            examples(6),
            ScriptedScores([0.1]),
            tmp_path / "checkpoint.safetensors",
            metrics,
        )
    return norms


def test_a_partial_accumulation_group_is_averaged_over_the_batches_it_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    alone = gradient_norms(monkeypatch, 1, tmp_path / "alone")
    partial = gradient_norms(monkeypatch, 4, tmp_path / "partial")
    assert len(alone) == len(partial) == 1
    assert partial[0] == pytest.approx(alone[0], rel=1e-4)
