"""Training the guard's adapter: AdamW, early stopping on the validation QWK, a wall-clock limit."""

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from banhammer.models.batching import LengthGroupedBatcher
from banhammer.models.early_stopping import EarlyStopping
from banhammer.models.errors import NonFiniteLossError
from banhammer.models.guard_adapter import AdapterStore
from banhammer.models.guard_autocast import guard_autocast
from banhammer.models.guard_batching import GuardBatch, LeftPaddingCollator, batchable
from banhammer.models.guard_loss import AnswerLoss
from banhammer.models.guard_outcome import GuardEpochRecord, GuardOutcome
from banhammer.models.guard_settings import GuardTrainingSettings
from banhammer.models.training_metrics import DvcLiveMetrics
from banhammer.models.wall_clock import WallClock


@dataclass(frozen=True)
class GuardTrainingExample:
    """The ids of one example with and without its parent, the length of its answer and its weight.

    Both sequences end in the same answer tokens. They are the same object when the example has
    no parent or its parent was dropped to fit, so the dropout of the parent changes nothing.
    """

    with_context: tuple[int, ...]
    without_context: tuple[int, ...]
    answer_length: int
    weight: float


@dataclass(frozen=True)
class GuardRun:
    """What one training run is given besides the model and the examples.

    `score` rates the model after each epoch (higher is better, `nan` when undefined), `adapters`
    keeps the best epoch's adapter, `metrics` logs the epochs, `rng` shuffles the batches and
    drops the parents, and `clock` says when training must stop.
    """

    score: Callable[[nn.Module], float]
    adapters: AdapterStore
    metrics: DvcLiveMetrics
    rng: np.random.Generator
    clock: WallClock
    context_dropout: float


@dataclass(frozen=True)
class _Schedule:
    optimizer: torch.optim.Optimizer
    scheduler: torch.optim.lr_scheduler.LRScheduler


class GuardTrainer:
    """Trains the adapter for at most `max_epochs` epochs, keeps its best epoch, obeys the clock.

    An epoch is one pass over the examples in length-grouped micro-batches (D25), the parent
    dropped from a share of the examples (doc 4.5), an AdamW step every `accumulation_batches`
    micro-batches after a linear warm-up, the gradient clipped. The forward pass runs under
    autocast and the loss, on the answer tokens only (`AnswerLoss`), in float32. After each epoch
    the injected scorer rates the model; a score that beats the best by `min_delta` saves the
    adapter, and training stops after `patience` epochs without one. When the clock says training
    must stop, the epoch ends where it is, is scored like any other and the run ends: the adapter
    is the best of the epochs scored. The adapter of the best epoch is loaded back at the end.
    """

    def __init__(
        self,
        settings: GuardTrainingSettings,
        batcher: LengthGroupedBatcher,
        collator: LeftPaddingCollator,
        device: torch.device,
        autocast_dtype: torch.dtype,
    ) -> None:
        """Take the settings, the batcher and collator of the micro-batches, device and dtype."""
        self._settings = settings
        self._batcher = batcher
        self._collator = collator
        self._device = device
        self._autocast_dtype = autocast_dtype
        self._loss = AnswerLoss()

    def optimizer(
        self, model: nn.Module
    ) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
        """AdamW over the trainable parameters of `model` and its warm-up schedule."""
        optimizer = torch.optim.AdamW(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            lr=self._settings.learning_rate,
            weight_decay=self._settings.weight_decay,
        )
        return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, self._warmup_factor)

    def batches(
        self,
        examples: Sequence[GuardTrainingExample],
        rng: np.random.Generator,
        context_dropout: float,
    ) -> Iterator[GuardBatch]:
        """The micro-batches of one epoch: every example once, parent dropped at random."""
        dropped = rng.random(len(examples)) < context_dropout
        chosen = [
            example.without_context if drop else example.with_context
            for example, drop in zip(examples, dropped, strict=True)
        ]
        for indices in self._batcher.batches(batchable(chosen), rng):
            yield self._collator.collate(
                [chosen[index] for index in indices],
                [examples[index].answer_length for index in indices],
                [examples[index].weight for index in indices],
            )

    def backward(self, model: nn.Module, batch: GuardBatch, divisor: int) -> torch.Tensor:
        """Run one micro-batch forward and backward, the gradient scaled by `1 / divisor`.

        Returns the detached loss as a scalar tensor on the device, so the caller reads it once per
        optimizer step and not once per micro-batch.

        Raises:
            NonFiniteLossError: The loss is NaN or infinite.
        """
        batch = batch.to(self._device)
        with guard_autocast(self._device, self._autocast_dtype):
            output = model(
                input_ids=batch.input_ids,
                attention_mask=batch.attention_mask,
                position_ids=batch.position_ids,
                use_cache=False,
                logits_to_keep=batch.keep,
            )
        loss = self._loss(output.logits, batch)
        if not torch.isfinite(loss):
            message = "the loss is not finite"
            raise NonFiniteLossError(message)
        torch.autograd.backward(loss / divisor)
        return loss.detach()

    def step(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        pending: int,
    ) -> float:
        """Take one optimizer step on `pending` accumulated micro-batches; the rate it used."""
        if pending != self._settings.accumulation_batches:
            scale = self._settings.accumulation_batches / pending
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(scale)
        torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            self._settings.max_grad_norm,
        )
        rate = float(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        return rate

    def train(
        self, model: nn.Module, examples: Sequence[GuardTrainingExample], run: GuardRun
    ) -> GuardOutcome:
        """Train `model` on `examples`; the best epoch's adapter ends up in `model` and on disk.

        Raises:
            NonFiniteLossError: A batch's loss is NaN or infinite.
        """
        schedule = _Schedule(*self.optimizer(model))
        stopper = EarlyStopping(self._settings.patience, self._settings.min_delta)
        records: list[GuardEpochRecord] = []
        best_epoch = 1
        timed_out = False
        for epoch in range(1, self._settings.max_epochs + 1):
            record, timed_out = self._run_epoch(model, examples, run, schedule, epoch)
            validation = run.score(model)
            records.append(
                record.model_copy(
                    update={"validation_qwk": None if math.isnan(validation) else validation}
                )
            )
            run.metrics.log_values(self._epoch_values(records[-1]))
            if stopper.update(validation):
                run.adapters.save(model)
                best_epoch = epoch
            if stopper.should_stop or timed_out:
                break
        run.adapters.load(model)
        best_score = stopper.best_score
        return GuardOutcome(
            epochs=tuple(records),
            best_epoch=best_epoch,
            best_validation_qwk=None if math.isnan(best_score) else best_score,
            stopped_early=stopper.should_stop,
            timed_out=timed_out,
        )

    def _run_epoch(
        self,
        model: nn.Module,
        examples: Sequence[GuardTrainingExample],
        run: GuardRun,
        schedule: _Schedule,
        epoch: int,
    ) -> tuple[GuardEpochRecord, bool]:
        accumulation = self._settings.accumulation_batches
        model.train()
        schedule.optimizer.zero_grad(set_to_none=True)
        total = torch.zeros((), device=self._device)
        step_loss = torch.zeros((), device=self._device)
        batches, pending, steps = 0, 0, 0
        rate = float(schedule.optimizer.param_groups[0]["lr"])
        timed_out = False
        for batch in self.batches(examples, run.rng, run.context_dropout):
            loss = self.backward(model, batch, accumulation)
            total += loss
            step_loss += loss
            batches += 1
            pending += 1
            if pending == accumulation:
                rate = self.step(model, schedule.optimizer, schedule.scheduler, pending)
                run.metrics.log_step(step_loss.item() / pending, rate)
                pending, steps = 0, steps + 1
                step_loss = torch.zeros((), device=self._device)
                if run.clock.training_expired:
                    timed_out = True
                    break
        if pending:
            rate = self.step(model, schedule.optimizer, schedule.scheduler, pending)
            run.metrics.log_step(step_loss.item() / pending, rate)
            steps += 1
        record = GuardEpochRecord(
            epoch=epoch,
            train_loss=total.item() / max(batches, 1),
            validation_qwk=None,
            learning_rate=rate,
            optimizer_steps=steps,
            partial=timed_out,
        )
        return record, timed_out

    def _warmup_factor(self, step: int) -> float:
        warmup = self._settings.warmup_steps
        return 1.0 if warmup == 0 else min(1.0, (step + 1) / warmup)

    @staticmethod
    def _epoch_values(record: GuardEpochRecord) -> dict[str, float]:
        values = {"train/loss": record.train_loss, "learning_rate": record.learning_rate}
        if record.validation_qwk is not None:
            values["validation/qwk"] = record.validation_qwk
        return values
