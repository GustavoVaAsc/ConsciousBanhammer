"""One outer fold with the guard: split, fine-tune, calibrate, score, write (D9, D42)."""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from banhammer.core.seeding import Seeder
from banhammer.models.all_data_report import AllDataProvenance, AllDataSizes, GuardAllDataReport
from banhammer.models.constants import ALL_DATA_FOLD, GUARD_BATCH_STREAM, INNER_SPLIT_STREAM
from banhammer.models.errors import WallClockLimitError
from banhammer.models.fold_artifacts import FoldArtifacts
from banhammer.models.guard_adapter import AdapterStore
from banhammer.models.guard_input_builder import GuardInputBuilder
from banhammer.models.guard_outcome import GuardOutcome
from banhammer.models.guard_parts import GuardParts, GuardRunSettings
from banhammer.models.guard_plan import GuardPlan
from banhammer.models.guard_preparation import GuardLengthReport
from banhammer.models.guard_scorer import GuardScorer
from banhammer.models.guard_trainer import GuardRun
from banhammer.models.joint_decoder import JointDecoder
from banhammer.models.prediction_frame import PredictionFrameBuilder
from banhammer.models.records import ModelsRecord
from banhammer.models.run_record import RunRecorder
from banhammer.models.temperature import Calibration, TemperatureScaler
from banhammer.models.training_metrics import DvcLiveMetrics
from banhammer.models.training_records import TrainingData
from banhammer.models.wall_clock import WallClock

logger = logging.getLogger(__name__)


class GuardFoldReport(ModelsRecord):
    """What one guard fold run did: the sizes, the fit of the rows to the window, the training.

    `n_dropped_by_inner_split` and `n_dropped_synthetic_by_inner_split` are as in `FoldReport`.
    `lengths` has the report of the training, validation and test rows against the window.
    `n_cited` is the number of test rows whose cited rule was scored (a predicted verdict other
    than V0), `off_grid_share` the share of raw predictions outside the valid grid before the
    joint decode, and `elapsed_seconds` the wall-clock time of the run so far.
    """

    fold: int
    n_train: int
    n_validation: int
    n_dropped_by_inner_split: int
    n_dropped_synthetic_by_inner_split: int
    n_test: int
    lengths: tuple[GuardLengthReport, ...]
    outcome: GuardOutcome
    calibration: Calibration
    off_grid_share: float
    n_cited: int
    elapsed_seconds: float


@dataclass(frozen=True)
class _Run:
    """What a fit needs besides the plan: where it writes, its seeds, its metrics and its record."""

    artifacts: FoldArtifacts
    seeder: Seeder
    metrics: DvcLiveMetrics
    recorder: RunRecorder


@dataclass(frozen=True)
class _Fitted:
    model: nn.Module
    scorer: GuardScorer
    outcome: GuardOutcome
    calibration: Calibration


class GuardFoldRunner:
    """Fine-tunes the guard on one outer fold, calibrates it and writes its test predictions.

    The cycle mirrors `FoldRunner`: the training rows of fold `k` are split by ruleset and channel
    as for the cross-encoder, the adapter is trained with early stopping on the verdict kappa of
    the validation rows and restored to its best epoch, the temperature of D9 is fitted on the
    validation rows, the test rows are scored, divided by the temperature, decoded on the valid
    grid (D7) and written in the frame the evaluation reads. Each run takes a new model from the
    injected factory and seeds everything from the seed. Run one fold per call; a process may run
    several in turn.
    """

    def __init__(
        self,
        run: GuardRunSettings,
        builder: GuardInputBuilder,
        model_factory: Callable[[], nn.Module],
        device: torch.device,
        clock: WallClock,
    ) -> None:
        """Take the settings, the input builder, a factory of fresh models, device and clock."""
        self._run = run
        self._builder = builder
        self._model_factory = model_factory
        self._device = device
        self._clock = clock
        self._parts = GuardParts(run, builder, device)
        self._startup_seconds = run.record.startup_seconds

    def run(self, data: TrainingData, fold: int, output_dir: Path) -> GuardFoldReport:
        """Train, calibrate and predict `fold` of `data`, writing into `<output_dir>/fold_<fold>`.

        Raises:
            TrainingDataError: The fold does not exist, has no training rows or no test rows.
            InnerSplitError: The training rows cannot be split into training and validation.
            CalibrationError: The validation set is smaller than `min_calibration_rows`.
            GuardInputTooLongError: The rules of a ruleset leave no room for a message token.
        """
        self._require_training_time(f"fold {fold}")
        seeder = Seeder(self._run.seed)
        seeder.seed_everything()
        planning = time.monotonic()
        plan = self._parts.planner().plan(
            data, fold, seeder.numpy_generator(f"{INNER_SPLIT_STREAM}.{fold}")
        )
        planning = time.monotonic() - planning
        artifacts = FoldArtifacts(output_dir, fold)
        artifacts.prepare()
        with RunRecorder(artifacts.directory, self._run.record) as recorder:
            recorder.add_seconds("setup", planning + self._startup())
            artifacts.write_truncated_pairs(plan.inputs.truncated)
            report = self._fit_and_predict(plan, (artifacts, seeder), recorder)
            artifacts.write_report(report)
            logger.info(
                "fold %d: %d train, %d validation, %d test rows; best epoch %d; "
                "temperature %.3f; %.0f s",
                fold,
                report.n_train,
                report.n_validation,
                report.n_test,
                report.outcome.best_epoch,
                report.calibration.temperature,
                report.elapsed_seconds,
            )
        return report

    def run_all_data(
        self, data: TrainingData, output_dir: Path, provenance: AllDataProvenance
    ) -> GuardAllDataReport:
        """Fine-tune on every unique pair and calibrate, writing into `<output_dir>/all`.

        The rows are split into inner training and validation rows as for a fold, the adapter
        stops early on the validation kappa and the temperature is fitted on the validation rows.
        There is no test set, so no predictions are written, and the model is not evaluated.

        Raises:
            InnerSplitError: The rows cannot be split into training and validation.
            CalibrationError: The validation set is smaller than `min_calibration_rows`.
            GuardInputTooLongError: The rules of a ruleset leave no room for a message token.
        """
        self._require_training_time("all data")
        seeder = Seeder(self._run.seed)
        seeder.seed_everything()
        planning = time.monotonic()
        plan = self._parts.planner().plan_all_data(
            data, seeder.numpy_generator(f"{INNER_SPLIT_STREAM}.{ALL_DATA_FOLD}")
        )
        planning = time.monotonic() - planning
        artifacts = FoldArtifacts(output_dir, None)
        artifacts.prepare()
        with (
            RunRecorder(artifacts.directory, self._run.record) as recorder,
            DvcLiveMetrics(artifacts.directory) as metrics,
        ):
            recorder.add_seconds("setup", planning + self._startup())
            artifacts.write_truncated_pairs(plan.inputs.truncated)
            fitted = self._fit(plan, _Run(artifacts, seeder, metrics, recorder))
            metrics.log_summary(self._summary(fitted))
            artifacts.write_calibration(fitted.calibration)
            report = GuardAllDataReport(
                **provenance.model_dump(),
                sizes=AllDataSizes(
                    n_pairs=len(plan.rows.train),
                    n_train=len(plan.inputs.train),
                    n_validation=len(plan.inputs.validation.examples),
                    n_dropped_by_inner_split=plan.split.dropped,
                    n_dropped_synthetic_by_inner_split=plan.split.dropped_synthetic,
                ),
                lengths=tuple(item for item in plan.inputs.lengths if item.role != "test"),
                outcome=fitted.outcome,
                calibration=fitted.calibration,
                elapsed_seconds=self._clock.elapsed_seconds,
            )
            artifacts.write_all_data_report(report)
            logger.info(
                "all data: %d pairs, %d train, %d validation rows; best epoch %d; temperature %.3f",
                report.sizes.n_pairs,
                report.sizes.n_train,
                report.sizes.n_validation,
                fitted.outcome.best_epoch,
                fitted.calibration.temperature,
            )
        return report

    def _require_training_time(self, label: str) -> None:
        if self._clock.training_expired:
            message = (
                f"{label}: the training time of llama_guard.max_hours is used up, so no run "
                "starts: it would write an untrained model"
            )
            raise WallClockLimitError(message)

    def _startup(self) -> float:
        seconds, self._startup_seconds = self._startup_seconds, 0.0
        return seconds

    def _fit_and_predict(
        self, plan: GuardPlan, where: tuple[FoldArtifacts, Seeder], recorder: RunRecorder
    ) -> GuardFoldReport:
        artifacts, seeder = where
        inputs = plan.inputs
        decoder = JointDecoder()
        with DvcLiveMetrics(artifacts.directory) as metrics:
            fitted = self._fit(plan, _Run(artifacts, seeder, metrics, recorder))
            with recorder.phase("score"):
                test = fitted.scorer.score(
                    fitted.model, inputs.test.prompts, inputs.test.rule_counts
                )
                decision = decoder.decode_pairs(
                    TemperatureScaler.apply(
                        test.pair_log_probabilities, fitted.calibration.temperature
                    )
                )
                cited = inputs.test.cited_rules(
                    plan.rows.rulesets, test.rule_positions, decision.verdicts.tolist()
                )
                result = PredictionFrameBuilder(decoder).from_decision(
                    inputs.test.examples, decision, cited
                )
            metrics.log_summary(self._summary(fitted) | {"off_grid_share": result.off_grid_share})
        artifacts.write_predictions(result.frame)
        artifacts.write_calibration(fitted.calibration)
        return GuardFoldReport(
            fold=plan.rows.fold,
            n_train=len(inputs.train),
            n_validation=len(inputs.validation.examples),
            n_dropped_by_inner_split=plan.split.dropped,
            n_dropped_synthetic_by_inner_split=plan.split.dropped_synthetic,
            n_test=len(inputs.test.examples),
            lengths=inputs.lengths,
            outcome=fitted.outcome,
            calibration=fitted.calibration,
            off_grid_share=result.off_grid_share,
            n_cited=sum(rule is not None for rule in cited),
            elapsed_seconds=self._clock.elapsed_seconds,
        )

    def _fit(self, plan: GuardPlan, run: _Run) -> _Fitted:
        inputs = plan.inputs
        decoder = JointDecoder()
        with run.recorder.phase("setup"):
            model = self._model_factory()
            scorer = self._parts.scorer()
            guard_run = GuardRun(
                score=self._parts.validation_score(scorer, inputs.validation),
                adapters=AdapterStore(run.artifacts.adapter_directory),
                metrics=run.metrics,
                rng=run.seeder.numpy_generator(f"{GUARD_BATCH_STREAM}.{plan.rows.fold}"),
                clock=self._clock,
                context_dropout=self._run.training.context_dropout,
            )
        with run.recorder.phase("train"):
            outcome = self._parts.trainer().train(model, inputs.train, guard_run)
        with run.recorder.phase("calibrate"):
            validation = scorer.score(model, inputs.validation.prompts)
            calibration = TemperatureScaler(self._run.training.calibration).fit(
                decoder.best_valid_per_verdict(validation.pair_log_probabilities),
                torch.tensor([item.verdict.ordinal for item in inputs.validation.examples]),
                torch.tensor([item.weight for item in inputs.validation.examples]),
            )
        return _Fitted(model, scorer, outcome, calibration)

    def _summary(self, fitted: _Fitted) -> dict[str, float]:
        return {
            "best_epoch": float(fitted.outcome.best_epoch),
            "temperature": fitted.calibration.temperature,
            "calibration_nll_before": fitted.calibration.nll_before,
            "calibration_nll_after": fitted.calibration.nll_after,
            "elapsed_seconds": self._clock.elapsed_seconds,
        }
