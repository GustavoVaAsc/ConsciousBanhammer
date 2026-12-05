"""One outer fold end to end: split, train, calibrate, predict, write (D9, D26, D42)."""

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import torch

from banhammer.core.seeding import Seeder
from banhammer.models.all_data_report import AllDataProvenance, AllDataReport, AllDataSizes
from banhammer.models.baseline import FlatBaseline
from banhammer.models.batching import LengthGroupedBatcher, PaddingCollator
from banhammer.models.checkpoints import CheckpointStore
from banhammer.models.classifier import RuleConditionedClassifier
from banhammer.models.constants import (
    BATCH_STREAM,
    INNER_SPLIT_STREAM,
    ModelKind,
)
from banhammer.models.epoch_batches import EpochBatches
from banhammer.models.errors import CalibrationError, TrainingDataError
from banhammer.models.example_encoder import ExampleEncoder
from banhammer.models.fold_artifacts import FoldArtifacts
from banhammer.models.inner_split import InnerSplit, InnerSplitter
from banhammer.models.input_builder import InputBuilder
from banhammer.models.joint_decoder import JointDecoder
from banhammer.models.loaded_encoder import LoadedEncoder
from banhammer.models.prediction_frame import PredictionFrameBuilder
from banhammer.models.records import EncodedMessage, ModelsRecord
from banhammer.models.run_record import RunRecord, RunRecorder
from banhammer.models.scoring import ScoreCollector
from banhammer.models.settings import ModelsSettings, TrainingSettings
from banhammer.models.temperature import Calibration, TemperatureScaler
from banhammer.models.trainable_model import TrainableModel
from banhammer.models.trainer import FoldTrainer
from banhammer.models.training_metrics import DvcLiveMetrics
from banhammer.models.training_outcome import TrainingOutcome
from banhammer.models.training_records import FoldData, TrainingData, TrainingExample
from banhammer.models.truncated_pairs import TruncatedPair, TruncatedPairs
from banhammer.models.validation_evaluator import ValidationEvaluator

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunSettings:
    """The sections of `params.yaml` a fold run reads and the seed of the `core` section."""

    training: TrainingSettings
    models: ModelsSettings
    seed: int
    record: RunRecord = field(default_factory=RunRecord)


class FoldReport(ModelsRecord):
    """What one fold run did: the sizes, the training outcome, the temperature and the decode.

    `n_dropped_by_inner_split` counts the training rows left out because they mixed a validation
    ruleset with a training channel or the reverse, and `n_dropped_synthetic_by_inner_split` those
    synthetic rows (D42 training-only examples) whose ruleset the split set aside for validation;
    `off_grid_share` is the share of raw test predictions outside the valid grid before the joint
    decode (doc 6.2).
    """

    fold: int
    kind: ModelKind
    n_train: int
    n_validation: int
    n_dropped_by_inner_split: int
    n_dropped_synthetic_by_inner_split: int
    n_test: int
    outcome: TrainingOutcome
    calibration: Calibration
    off_grid_share: float


@dataclass(frozen=True)
class _Run:
    """What a fit needs besides the rows: where it writes, its seeds, its metrics and its record."""

    artifacts: FoldArtifacts
    seeder: Seeder
    metrics: DvcLiveMetrics
    recorder: RunRecorder


@dataclass(frozen=True)
class _Fitted:
    model: TrainableModel
    collector: ScoreCollector
    encoder: ExampleEncoder
    outcome: TrainingOutcome
    calibration: Calibration


class FoldRunner:
    """Trains one model on one outer fold, calibrates it and writes its test predictions.

    The cycle for fold `k`: the training rows of `k` are split into inner training and
    validation rows by ruleset and channel (D42); the model is trained with early stopping on
    the validation kappa and restored to its best epoch; the temperature of D9 is fitted on the
    validation rows, by the NLL of the joint verdict distribution the frame writes (one T
    divides the verdict logits and the severity log-probabilities), with the weights of the
    examples; the test rows of `k` are scored, the scores divided by the temperature, decoded on
    the valid grid (D7), and written in the frame the evaluation reads. Each run takes a new
    encoder from the injected factory and seeds everything from the seed, so a run cannot
    inherit state from another and repeats exactly on the same device. Run one fold per process,
    which is also what a DVC `foreach` does.
    """

    def __init__(
        self,
        run: RunSettings,
        builder: InputBuilder,
        encoders: Callable[[], LoadedEncoder],
        device: torch.device,
        kind: ModelKind,
    ) -> None:
        """Take the settings, the input builder, a factory of fresh encoders, device and kind."""
        self._run = run
        self._builder = builder
        self._encoders = encoders
        self._device = device
        self._kind = kind

    def run(self, data: TrainingData, fold: int, output_dir: Path) -> FoldReport:
        """Train, calibrate and predict `fold` of `data`, writing into `<output_dir>/fold_<fold>`.

        Raises:
            TrainingDataError: The fold does not exist, has no training rows or no test rows.
            InnerSplitError: The training rows cannot be split into training and validation.
            CalibrationError: The inner validation set has fewer than
                `training.min_calibration_rows` rows, so no temperature can be fitted on it.
        """
        seeder = Seeder(self._run.seed)
        seeder.seed_everything()
        rows = data.fold(fold)
        if not rows.test:
            message = f"fold {fold} has no test rows"
            raise TrainingDataError(message)
        split = InnerSplitter(
            self._run.training.validation, seeder.numpy_generator(f"{INNER_SPLIT_STREAM}.{fold}")
        ).split(rows.train)
        self._require_enough_validation_rows(f"fold {fold}", len(split.validation))
        artifacts = FoldArtifacts(output_dir, fold)
        artifacts.prepare()
        with RunRecorder(artifacts.directory, self._run.record) as recorder:
            report = self._fit_and_predict(rows, split, (artifacts, seeder), recorder)
            artifacts.write_report(report)
            logger.info(
                "fold %d: %d train, %d validation, %d test rows; best epoch %d; temperature %.3f",
                fold,
                report.n_train,
                report.n_validation,
                report.n_test,
                report.outcome.best_epoch,
                report.calibration.temperature,
            )
        return report

    def run_all_data(
        self, data: TrainingData, output_dir: Path, provenance: AllDataProvenance
    ) -> AllDataReport:
        """Train and calibrate on every unique pair, writing into `<output_dir>/all`.

        The training rows are the unique pairs of `data` (`TrainingData.all_data`), split into
        inner training and validation rows as for a fold; the model stops early on the validation
        kappa and the temperature is fitted on the validation rows. There is no test set, so no
        predictions are written, and the model is not evaluated: see `AllDataReport`.

        Raises:
            InnerSplitError: The rows cannot be split into training and validation.
            CalibrationError: The inner validation set has fewer than
                `training.min_calibration_rows` rows.
        """
        seeder = Seeder(self._run.seed)
        seeder.seed_everything()
        rows = data.all_data()
        split = InnerSplitter(
            self._run.training.validation,
            seeder.numpy_generator(f"{INNER_SPLIT_STREAM}.{rows.fold}"),
        ).split(rows.train)
        self._require_enough_validation_rows("all data", len(split.validation))
        artifacts = FoldArtifacts(output_dir, None)
        artifacts.prepare()
        with (
            RunRecorder(artifacts.directory, self._run.record) as recorder,
            DvcLiveMetrics(artifacts.directory) as metrics,
        ):
            fitted = self._fit(rows, split, _Run(artifacts, seeder, metrics, recorder))
            metrics.log_summary(self._summary(fitted.outcome, fitted.calibration))
            outcome, calibration = fitted.outcome, fitted.calibration
            artifacts.write_calibration(calibration)
            report = AllDataReport(
                **provenance.model_dump(),
                sizes=AllDataSizes(
                    n_pairs=len(rows.train),
                    n_train=len(split.train),
                    n_validation=len(split.validation),
                    n_dropped_by_inner_split=split.dropped,
                    n_dropped_synthetic_by_inner_split=split.dropped_synthetic,
                ),
                outcome=outcome,
                calibration=calibration,
            )
            artifacts.write_all_data_report(report)
            logger.info(
                "all data: %d pairs, %d train, %d validation rows; best epoch %d; temperature %.3f",
                report.sizes.n_pairs,
                report.sizes.n_train,
                report.sizes.n_validation,
                outcome.best_epoch,
                calibration.temperature,
            )
        return report

    def _require_enough_validation_rows(self, label: str, validation_rows: int) -> None:
        minimum = self._run.training.min_calibration_rows
        if validation_rows < minimum:
            message = (
                f"{label}: the inner validation set has {validation_rows} rows, fewer than "
                f"the {minimum} that training.min_calibration_rows asks for to fit a temperature"
            )
            raise CalibrationError(message)

    def _fit_and_predict(
        self,
        rows: FoldData,
        split: InnerSplit,
        where: tuple[FoldArtifacts, Seeder],
        recorder: RunRecorder,
    ) -> FoldReport:
        artifacts, seeder = where
        with DvcLiveMetrics(artifacts.directory) as metrics:
            fitted = self._fit(rows, split, _Run(artifacts, seeder, metrics, recorder))
            with recorder.phase("score"):
                test = [fitted.encoder.encode(item).with_context for item in rows.test]
                result = PredictionFrameBuilder(JointDecoder()).build(
                    rows.test,
                    fitted.collector.collect(fitted.model, test),
                    fitted.calibration.temperature,
                    rows.rulesets,
                )
            metrics.log_summary(
                self._summary(fitted.outcome, fitted.calibration)
                | {"off_grid_share": result.off_grid_share}
            )
        artifacts.write_predictions(result.frame)
        artifacts.write_calibration(fitted.calibration)
        return FoldReport(
            fold=rows.fold,
            kind=self._kind,
            n_train=len(split.train),
            n_validation=len(split.validation),
            n_dropped_by_inner_split=split.dropped,
            n_dropped_synthetic_by_inner_split=split.dropped_synthetic,
            n_test=len(rows.test),
            outcome=fitted.outcome,
            calibration=fitted.calibration,
            off_grid_share=result.off_grid_share,
        )

    def _fit(self, rows: FoldData, split: InnerSplit, run: _Run) -> _Fitted:
        training = self._run.training
        with run.recorder.phase("setup"):
            encoder = ExampleEncoder(
                self._builder, rows.rulesets, flat=self._kind is ModelKind.FLAT
            )
            run.artifacts.write_truncated_pairs(self._truncated(encoder, rows, split))
            validation = [encoder.encode(item).with_context for item in split.validation]
            batcher = LengthGroupedBatcher(self._run.models.batching)
            collator = PaddingCollator(self._builder.pad_token_id)
            collector = ScoreCollector(
                batcher, collator, self._device, training.torch_autocast_dtype
            )
            model = self._model()
            trainer = FoldTrainer(
                training,
                self._device,
                EpochBatches(batcher, collator, training.context_dropout),
                CheckpointStore(),
                run.seeder.numpy_generator(f"{BATCH_STREAM}.{rows.fold}"),
            )
            train = [encoder.encode(item) for item in split.train]
        with run.recorder.phase("train"):
            outcome = trainer.train(
                model,
                train,
                ValidationEvaluator(collector, JointDecoder(), validation),
                run.artifacts.checkpoint_path,
                run.metrics,
            )
        with run.recorder.phase("calibrate"):
            calibration = self._calibrate(collector, model, split.validation, validation)
        return _Fitted(model, collector, encoder, outcome, calibration)

    @staticmethod
    def _truncated(encoder: ExampleEncoder, rows: FoldData, split: InnerSplit) -> TruncatedPairs:
        roles = (("train", split.train), ("validation", split.validation), ("test", rows.test))
        pairs = []
        for role, examples in roles:
            for item in examples:
                cuts = encoder.cuts(item)
                if cuts.message_cut or cuts.parent_cut:
                    pairs.append(
                        TruncatedPair(
                            pair_id=item.pair_id,
                            role=role,
                            message_cut=cuts.message_cut,
                            parent_cut=cuts.parent_cut,
                        )
                    )
        return TruncatedPairs(pairs=tuple(pairs))

    def _calibrate(
        self,
        collector: ScoreCollector,
        model: TrainableModel,
        examples: tuple[TrainingExample, ...],
        validation: list[EncodedMessage],
    ) -> Calibration:
        scores = collector.collect(model, validation)
        return TemperatureScaler(self._run.training.calibration).fit(
            scores.verdict_logits,
            torch.tensor([item.verdict.ordinal for item in examples]),
            torch.tensor([item.weight for item in examples]),
            scores.severity_log_probabilities,
        )

    def _model(self) -> TrainableModel:
        loaded = self._encoders()
        build = (
            RuleConditionedClassifier if self._kind is ModelKind.RULE_CONDITIONED else FlatBaseline
        )
        return build(
            loaded.module,
            loaded.hidden_size,
            self._run.models,
            self._device,
            self._run.training.torch_dtype,
        )

    @staticmethod
    def _summary(outcome: TrainingOutcome, calibration: Calibration) -> dict[str, float]:
        summary = {
            "best_epoch": float(outcome.best_epoch),
            "temperature": calibration.temperature,
            "calibration_nll_before": calibration.nll_before,
            "calibration_nll_after": calibration.nll_after,
        }
        if outcome.best_validation_qwk is not None:
            summary["best_validation_qwk"] = outcome.best_validation_qwk
        return summary
