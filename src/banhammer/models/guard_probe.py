"""The benchmark and the smoke run of the guard: a few real steps, to find out before paying."""

import logging
import math
import time
from collections.abc import Callable, Iterable
from itertools import islice

import torch
from torch import nn

from banhammer.core.seeding import Seeder
from banhammer.models.constants import (
    BYTES_PER_GIB,
    GUARD_BATCH_STREAM,
    INNER_SPLIT_STREAM,
    SECONDS_PER_HOUR,
)
from banhammer.models.fold_artifacts import FoldArtifacts
from banhammer.models.guard_adapter import AdapterStore
from banhammer.models.guard_batching import GuardBatch
from banhammer.models.guard_input_builder import GuardInputBuilder
from banhammer.models.guard_model import set_gradient_checkpointing
from banhammer.models.guard_parts import GuardParts, GuardRunSettings
from banhammer.models.guard_plan import GuardPlan
from banhammer.models.guard_probe_records import (
    BenchmarkReport,
    ScoringProbe,
    SmokeReport,
    TrainingProbe,
)
from banhammer.models.guard_trainer import GuardTrainer
from banhammer.models.joint_decoder import JointDecoder
from banhammer.models.prediction_frame import PredictionFrameBuilder
from banhammer.models.training_records import TrainingData

logger = logging.getLogger(__name__)


class GuardProbe:
    """Runs a few real steps of the guard on a fold, to measure it or to check that it works.

    `benchmark` times training micro-batches with gradient checkpointing on and then off, and
    the scoring of prompts with their cited rule, reports the peak memory of each, and estimates
    the time and the cost of the fold from the fold's real row counts. `smoke` trains a handful of
    steps, scores a few validation and test pairs, saves and reloads the adapter and writes a
    frame, so a bug in any stage shows before a paid run. Both build a fresh model from the
    injected factory, on the real data, with the settings of the run, and keep no result.
    """

    def __init__(
        self,
        run: GuardRunSettings,
        builder: GuardInputBuilder,
        model_factory: Callable[[], nn.Module],
        device: torch.device,
    ) -> None:
        """Take the settings, the input builder, a factory of fresh models and the device."""
        self._run = run
        self._model_factory = model_factory
        self._device = device
        self._parts = GuardParts(run, builder, device)

    def benchmark(
        self, data: TrainingData, fold: int, price_per_hour: float | None
    ) -> BenchmarkReport:
        """Measure speed and memory on `fold` and estimate its time and its cost at the price."""
        seeder = Seeder(self._run.seed)
        seeder.seed_everything()
        plan = self._plan(data, fold, seeder)
        trainer = self._parts.trainer()
        batches = list(
            islice(self._epoch(trainer, plan, seeder), self._run.guard.benchmark_steps + 1)
        )
        model = self._model_factory()
        training = tuple(
            self._time_training(model, trainer, batches, checkpointing=mode)
            for mode in (True, False)
        )
        return self._report(plan, training, self._time_scoring(model, plan), price_per_hour)

    def smoke(self, data: TrainingData, fold: int, artifacts: FoldArtifacts) -> SmokeReport:
        """Train a few steps, score a few pairs, round-trip the adapter and write their frame."""
        started = time.perf_counter()
        seeder = Seeder(self._run.seed)
        seeder.seed_everything()
        plan = self._plan(data, fold, seeder)
        guard = self._run.guard
        trainer = self._parts.trainer()
        model = self._model_factory()
        losses = self._train_steps(
            model, trainer, islice(self._epoch(trainer, plan, seeder), guard.smoke_steps)
        )
        artifacts.prepare()
        round_trip = self._adapter_round_trip(model, AdapterStore(artifacts.adapter_directory))
        scorer = self._parts.scorer()
        validation = plan.inputs.validation.head(guard.smoke_pairs)
        kappa = self._parts.validation_score(scorer, validation)(model)
        test = plan.inputs.test.head(guard.smoke_pairs)
        scores = scorer.score(model, test.prompts, test.rule_counts)
        decision = JointDecoder().decode_pairs(scores.pair_log_probabilities)
        cited = test.cited_rules(
            plan.rows.rulesets, scores.rule_positions, decision.verdicts.tolist()
        )
        result = PredictionFrameBuilder(JointDecoder()).from_decision(
            test.examples, decision, cited
        )
        artifacts.write_predictions(result.frame)
        return SmokeReport(
            fold=fold,
            steps=len(losses),
            first_loss=losses[0],
            last_loss=losses[-1],
            validation_rows=len(validation.examples),
            validation_qwk=None if math.isnan(kappa) else kappa,
            test_rows=len(test.examples),
            cited_rows=sum(rule is not None for rule in cited),
            off_grid_share=result.off_grid_share,
            adapter_round_trip=round_trip,
            peak_memory_gib=self._peak_memory_gib(),
            elapsed_seconds=time.perf_counter() - started,
        )

    def _plan(self, data: TrainingData, fold: int, seeder: Seeder) -> GuardPlan:
        return self._parts.planner().plan(
            data, fold, seeder.numpy_generator(f"{INNER_SPLIT_STREAM}.{fold}")
        )

    def _epoch(
        self, trainer: GuardTrainer, plan: GuardPlan, seeder: Seeder
    ) -> Iterable[GuardBatch]:
        return trainer.batches(
            plan.inputs.train,
            seeder.numpy_generator(f"{GUARD_BATCH_STREAM}.{plan.rows.fold}"),
            self._run.training.context_dropout,
        )

    def _train_steps(
        self, model: nn.Module, trainer: GuardTrainer, batches: Iterable[GuardBatch]
    ) -> list[float]:
        optimizer, scheduler = trainer.optimizer(model)
        model.train()
        losses: list[float] = []
        for batch in batches:
            losses.append(float(trainer.backward(model, batch, 1)))
            trainer.step(model, optimizer, scheduler, 1)
        return losses

    def _time_training(
        self,
        model: nn.Module,
        trainer: GuardTrainer,
        batches: list[GuardBatch],
        *,
        checkpointing: bool,
    ) -> TrainingProbe:
        set_gradient_checkpointing(model, enabled=checkpointing)
        optimizer, scheduler = trainer.optimizer(model)
        accumulation = self._run.guard.training.accumulation_batches
        self._reset_peak_memory()
        model.train()
        rows = tokens = pending = 0
        started = 0.0
        try:
            for position, batch in enumerate(batches):
                if position == 1:
                    self._synchronize()
                    started = time.perf_counter()
                trainer.backward(model, batch, accumulation)
                pending += 1
                if pending == accumulation:
                    trainer.step(model, optimizer, scheduler, pending)
                    pending = 0
                if position >= 1:
                    rows += batch.input_ids.shape[0]
                    tokens += batch.token_count
            self._synchronize()
        except torch.cuda.OutOfMemoryError:
            optimizer.zero_grad(set_to_none=True)
            self._free_memory()
            return TrainingProbe(
                gradient_checkpointing=checkpointing,
                out_of_memory=True,
                sequences_per_second=None,
                tokens_per_second=None,
                peak_memory_gib=self._peak_memory_gib(),
            )
        optimizer.zero_grad(set_to_none=True)
        seconds = max(time.perf_counter() - started, 1e-9)
        return TrainingProbe(
            gradient_checkpointing=checkpointing,
            out_of_memory=False,
            sequences_per_second=rows / seconds,
            tokens_per_second=tokens / seconds,
            peak_memory_gib=self._peak_memory_gib(),
        )

    def _time_scoring(self, model: nn.Module, plan: GuardPlan) -> ScoringProbe:
        guard = self._run.guard
        validation = plan.inputs.validation.head(
            guard.benchmark_scoring_batches * guard.eval_max_rows
        )
        self._free_memory()
        self._reset_peak_memory()
        self._synchronize()
        started = time.perf_counter()
        self._parts.scorer().score(model, validation.prompts, validation.rule_counts)
        self._synchronize()
        seconds = max(time.perf_counter() - started, 1e-9)
        return ScoringProbe(
            sequences_per_second=len(validation.prompts) / seconds,
            peak_memory_gib=self._peak_memory_gib(),
        )

    def _report(
        self,
        plan: GuardPlan,
        training: tuple[TrainingProbe, ...],
        scoring: ScoringProbe,
        price_per_hour: float | None,
    ) -> BenchmarkReport:
        guard = self._run.guard
        inputs = plan.inputs
        epochs = guard.training.max_epochs
        configured = next(
            probe
            for probe in training
            if probe.gradient_checkpointing == guard.training.gradient_checkpointing
        )
        training_hours = (
            None
            if configured.sequences_per_second is None
            else len(inputs.train) * epochs / configured.sequences_per_second / SECONDS_PER_HOUR
        )
        scoring_hours = (
            (len(inputs.validation.examples) * (epochs + 1) + len(inputs.test.examples))
            / scoring.sequences_per_second
            / SECONDS_PER_HOUR
        )
        fold_hours = None if training_hours is None else training_hours + scoring_hours
        return BenchmarkReport(
            fold=plan.rows.fold,
            window=guard.max_length,
            micro_batch_rows=guard.batching.max_rows,
            accumulation_batches=guard.training.accumulation_batches,
            device=self._device_name(),
            n_train=len(inputs.train),
            n_validation=len(inputs.validation.examples),
            n_test=len(inputs.test.examples),
            epochs=epochs,
            lengths=inputs.lengths,
            training=training,
            scoring=scoring,
            estimated_training_hours=training_hours,
            estimated_scoring_hours=scoring_hours,
            estimated_fold_hours=fold_hours,
            max_hours=guard.max_hours,
            exceeds_max_hours=None if fold_hours is None else fold_hours > guard.max_hours,
            price_per_hour=price_per_hour,
            estimated_fold_cost=(
                None
                if fold_hours is None or price_per_hour is None
                else fold_hours * price_per_hour
            ),
        )

    @staticmethod
    def _adapter_round_trip(model: nn.Module, store: AdapterStore) -> bool:
        before = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        store.save(model)
        with torch.no_grad():
            for name in before:
                model.get_parameter(name).zero_()
        store.load(model)
        return all(torch.equal(model.get_parameter(name), saved) for name, saved in before.items())

    def _device_name(self) -> str:
        if self._device.type == "cuda":
            return torch.cuda.get_device_name(self._device)
        return self._device.type

    def _peak_memory_gib(self) -> float | None:
        if self._device.type != "cuda":
            return None
        return torch.cuda.max_memory_allocated(self._device) / BYTES_PER_GIB

    def _reset_peak_memory(self) -> None:
        if self._device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self._device)

    def _synchronize(self) -> None:
        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)

    def _free_memory(self) -> None:
        if self._device.type == "cuda":
            torch.cuda.empty_cache()
