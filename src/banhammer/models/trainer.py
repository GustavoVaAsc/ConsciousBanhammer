"""Training one fold: AdamW on fp32 master weights, early stopping on the validation QWK (D26)."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from banhammer.models.autocast_loss import AutocastedLoss
from banhammer.models.checkpoints import CheckpointStore
from banhammer.models.early_stopping import EarlyStopping
from banhammer.models.epoch_batches import EpochBatches
from banhammer.models.errors import NonFiniteLossError
from banhammer.models.example_encoder import EncodedExample
from banhammer.models.settings import TrainingSettings
from banhammer.models.trainable_model import TrainableModel
from banhammer.models.training_metrics import DvcLiveMetrics
from banhammer.models.training_outcome import EpochRecord, TrainingOutcome
from banhammer.models.validation_evaluator import ValidationScorer

LOSS_TERMS = 4


@dataclass(frozen=True)
class _EpochLosses:
    total: float
    violation: float
    severity: float
    verdict: float
    learning_rate: float


class FoldTrainer:
    """Trains a model for at most `training.max_epochs` epochs and keeps its best epoch.

    Each epoch is one pass over the examples in the batches of `EpochBatches`, a step of AdamW
    every `accumulation_batches` batches (a partial group at the end of the epoch also steps, with
    its gradient averaged over the batches it holds, not over `accumulation_batches`), a
    linear warm-up of the learning rate over `warmup_steps` steps and gradient clipping. The
    forward pass is under bf16 autocast over float32 master weights (`AutocastedLoss`), as in
    the throughput benchmark. After each epoch the model is scored by the injected scorer; a
    score that beats the best by `min_delta` is saved as a safetensors checkpoint, and training
    stops after `patience` epochs without one. The model is left as the best epoch (loaded back
    from its checkpoint). The generator it takes decides the shuffling and the context dropout,
    so a seed repeats the run on the same device.
    """

    def __init__(
        self,
        settings: TrainingSettings,
        device: torch.device,
        batches: EpochBatches,
        checkpoints: CheckpointStore,
        rng: np.random.Generator,
    ) -> None:
        """Take the settings, device, batch source, checkpoint store and random generator."""
        self._settings = settings
        self._device = device
        self._batches = batches
        self._checkpoints = checkpoints
        self._rng = rng
        self._loss = AutocastedLoss(device, settings.torch_autocast_dtype)

    def train(
        self,
        model: TrainableModel,
        examples: Sequence[EncodedExample],
        scorer: ValidationScorer,
        checkpoint_path: Path,
        metrics: DvcLiveMetrics,
    ) -> TrainingOutcome:
        """Train `model` on `examples`; the best epoch's weights end up in `model` and the file.

        Raises:
            NonFiniteLossError: A batch's loss is NaN or infinite.
        """
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self._settings.learning_rate,
            weight_decay=self._settings.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, self._warmup_factor)
        stopper = EarlyStopping(self._settings.patience, self._settings.min_delta)
        records: list[EpochRecord] = []
        best_epoch = 1
        for epoch in range(1, self._settings.max_epochs + 1):
            losses = self._run_epoch(model, examples, (optimizer, scheduler), (epoch, metrics))
            score = scorer.score(model)
            records.append(self._record(epoch, losses, score))
            metrics.log_epoch(records[-1])
            if stopper.update(score):
                self._checkpoints.save(model, checkpoint_path)
                best_epoch = epoch
            if stopper.should_stop:
                break
        self._checkpoints.load(model, checkpoint_path)
        best_score = stopper.best_score
        return TrainingOutcome(
            epochs=tuple(records),
            best_epoch=best_epoch,
            best_validation_qwk=None if math.isnan(best_score) else best_score,
            stopped_early=stopper.should_stop,
        )

    def _warmup_factor(self, step: int) -> float:
        warmup = self._settings.warmup_steps
        return 1.0 if warmup == 0 else min(1.0, (step + 1) / warmup)

    def _run_epoch(
        self,
        model: TrainableModel,
        examples: Sequence[EncodedExample],
        schedule: tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler],
        progress: tuple[int, DvcLiveMetrics],
    ) -> _EpochLosses:
        optimizer, scheduler = schedule
        epoch, metrics = progress
        model.train()
        totals = torch.zeros(LOSS_TERMS, device=self._device)
        batches = 0
        pending = 0
        step_loss = torch.zeros((), device=self._device)
        learning_rate = optimizer.param_groups[0]["lr"]
        optimizer.zero_grad(set_to_none=True)
        for batch in self._batches.epoch(examples, self._rng):
            breakdown = self._loss(model, batch.to(self._device))
            if not torch.isfinite(breakdown.total):
                message = f"the loss is not finite in epoch {epoch}, batch {batches + 1}"
                raise NonFiniteLossError(message)
            torch.autograd.backward(breakdown.total / self._settings.accumulation_batches)
            totals += torch.stack(
                [breakdown.total, breakdown.violation, breakdown.severity, breakdown.verdict]
            ).detach()
            batches += 1
            pending += 1
            step_loss += breakdown.total.detach()
            if pending == self._settings.accumulation_batches:
                learning_rate = self._step(model, optimizer, scheduler, pending)
                metrics.log_step(step_loss.item() / pending, learning_rate)
                pending = 0
                step_loss = torch.zeros((), device=self._device)
        if pending:
            learning_rate = self._step(model, optimizer, scheduler, pending)
            metrics.log_step(step_loss.item() / pending, learning_rate)
        total, violation, severity, verdict = (totals / max(batches, 1)).tolist()
        return _EpochLosses(total, violation, severity, verdict, float(learning_rate))

    def _step(
        self,
        model: TrainableModel,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        pending: int,
    ) -> float:
        if pending != self._settings.accumulation_batches:
            scale = self._settings.accumulation_batches / pending
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(scale)
        torch.nn.utils.clip_grad_norm_(model.parameters(), self._settings.max_grad_norm)
        learning_rate = float(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        return learning_rate

    @staticmethod
    def _record(epoch: int, losses: _EpochLosses, score: float) -> EpochRecord:
        return EpochRecord(
            epoch=epoch,
            train_loss=losses.total,
            violation_loss=losses.violation,
            severity_loss=losses.severity,
            verdict_loss=losses.verdict,
            validation_qwk=None if math.isnan(score) else score,
            learning_rate=losses.learning_rate,
        )
