"""S5 models: cross-encoder, ordinal loss, joint decode, baseline, keywords, benchmark, training.

The pieces are the rule-conditioned cross-encoder with its cumulative-link loss and joint decode,
the flat baseline, the keyword matcher, the throughput benchmark (D7, D10, D18, D25, D26) and the
training of one outer fold: the training input contract, the trainer, temperature scaling and the
predictions frame the evaluation reads (D9, D42). `models` imports only `core`. `EncoderLoader` is
exported lazily, so importing this package does not import `transformers`; `SyntheticStack`, which
builds a tiny random model, is not exported (import it from `banhammer.models.synthetic_stack`).
"""

from importlib import import_module
from typing import TYPE_CHECKING

from banhammer.models.autocast_loss import AutocastedLoss
from banhammer.models.baseline import FlatBaseline
from banhammer.models.batching import (
    BatchTargets,
    LengthGroupedBatcher,
    ModelBatch,
    PaddingCollator,
)
from banhammer.models.checkpoints import CheckpointStore
from banhammer.models.classifier import RuleConditionedClassifier
from banhammer.models.constants import (
    BENCHMARK_SECTION,
    CALIBRATION_FILE_NAME,
    CHECKPOINT_FILE_NAME,
    EXAMPLES_FILE_NAME,
    FOLD_REPORT_FILE_NAME,
    MODELS_SECTION,
    PREDICTIONS_FILE_NAME,
    RULESETS_FILE_NAME,
    TRAINING_SECTION,
    ExampleRole,
    ModelKind,
    PredictionColumn,
)
from banhammer.models.early_stopping import EarlyStopping
from banhammer.models.epoch_batches import EpochBatches
from banhammer.models.errors import (
    CalibrationError,
    CheckpointError,
    InnerSplitError,
    InputTooLongError,
    InvalidBatchError,
    InvalidKeywordError,
    MetricsClosedError,
    MissingPadTokenError,
    ModelsError,
    NonFiniteLossError,
    NotFastTokenizerError,
    TrainingDataError,
    UnknownEncoderError,
    UnpinnedEncoderError,
)
from banhammer.models.example_encoder import EncodedExample, ExampleEncoder
from banhammer.models.fold_artifacts import FoldArtifacts
from banhammer.models.fold_runner import FoldReport, FoldRunner, RunSettings
from banhammer.models.inner_split import InnerSplit, InnerSplitter
from banhammer.models.input_builder import InputBuilder
from banhammer.models.joint_decoder import JointDecision, JointDecoder
from banhammer.models.keywords import KeywordHit, KeywordMatcher, NormalizedText, TextNormalizer
from banhammer.models.loaded_encoder import LoadedEncoder
from banhammer.models.multi_task_loss import MultiTaskLoss
from banhammer.models.ordinal import CumulativeLinkLoss
from banhammer.models.outputs import (
    BaselineOutput,
    ClassifierOutput,
    LossBreakdown,
    MessageScores,
    Prediction,
)
from banhammer.models.pooled_encoder import PooledEncoder
from banhammer.models.prediction_frame import PredictionFrameBuilder, PredictionResult
from banhammer.models.records import EncodedMessage, MessageLabels, MessageText, RuleItem
from banhammer.models.scoring import CollectedScores, ScoreCollector
from banhammer.models.settings import (
    BenchmarkSettings,
    CalibrationSettings,
    EncoderSpec,
    InputLayoutSettings,
    KeywordSettings,
    LengthProfile,
    LossWeights,
    ModelsSettings,
    PrecisionSettings,
    TrainingLocationSettings,
    TrainingSettings,
    ValidationSplitSettings,
)
from banhammer.models.synthetic_messages import SyntheticMessages, TokenSpace
from banhammer.models.synthetic_training_data import SyntheticSpec, SyntheticTrainingData
from banhammer.models.temperature import Calibration, TemperatureScaler
from banhammer.models.throughput import ThroughputBenchmark, ThroughputResult
from banhammer.models.throughput_runner import ThroughputRunner
from banhammer.models.trainable_model import TrainableModel
from banhammer.models.trainer import FoldTrainer
from banhammer.models.training_metrics import DvcLiveMetrics
from banhammer.models.training_outcome import EpochRecord, TrainingOutcome
from banhammer.models.training_records import (
    EvaluationAttributes,
    FoldData,
    RuleEntry,
    RulesetDefinition,
    TrainingData,
    TrainingExample,
)
from banhammer.models.training_store import TrainingDataStore
from banhammer.models.validation_evaluator import ValidationEvaluator, ValidationScorer
from banhammer.models.validation_metric import verdict_quadratic_kappa

if TYPE_CHECKING:
    from banhammer.models.encoder_loader import EncoderLoader

__all__ = [
    "BENCHMARK_SECTION",
    "CALIBRATION_FILE_NAME",
    "CHECKPOINT_FILE_NAME",
    "EXAMPLES_FILE_NAME",
    "FOLD_REPORT_FILE_NAME",
    "MODELS_SECTION",
    "PREDICTIONS_FILE_NAME",
    "RULESETS_FILE_NAME",
    "TRAINING_SECTION",
    "AutocastedLoss",
    "BaselineOutput",
    "BatchTargets",
    "BenchmarkSettings",
    "Calibration",
    "CalibrationError",
    "CalibrationSettings",
    "CheckpointError",
    "CheckpointStore",
    "ClassifierOutput",
    "CollectedScores",
    "CumulativeLinkLoss",
    "DvcLiveMetrics",
    "EarlyStopping",
    "EncodedExample",
    "EncodedMessage",
    "EncoderLoader",
    "EncoderSpec",
    "EpochBatches",
    "EpochRecord",
    "EvaluationAttributes",
    "ExampleEncoder",
    "ExampleRole",
    "FlatBaseline",
    "FoldArtifacts",
    "FoldData",
    "FoldReport",
    "FoldRunner",
    "FoldTrainer",
    "InnerSplit",
    "InnerSplitError",
    "InnerSplitter",
    "InputBuilder",
    "InputLayoutSettings",
    "InputTooLongError",
    "InvalidBatchError",
    "InvalidKeywordError",
    "JointDecision",
    "JointDecoder",
    "KeywordHit",
    "KeywordMatcher",
    "KeywordSettings",
    "LengthGroupedBatcher",
    "LengthProfile",
    "LoadedEncoder",
    "LossBreakdown",
    "LossWeights",
    "MessageLabels",
    "MessageScores",
    "MessageText",
    "MetricsClosedError",
    "MissingPadTokenError",
    "ModelBatch",
    "ModelKind",
    "ModelsError",
    "ModelsSettings",
    "MultiTaskLoss",
    "NonFiniteLossError",
    "NormalizedText",
    "NotFastTokenizerError",
    "PaddingCollator",
    "PooledEncoder",
    "PrecisionSettings",
    "Prediction",
    "PredictionColumn",
    "PredictionFrameBuilder",
    "PredictionResult",
    "RuleConditionedClassifier",
    "RuleEntry",
    "RuleItem",
    "RulesetDefinition",
    "RunSettings",
    "ScoreCollector",
    "SyntheticMessages",
    "SyntheticSpec",
    "SyntheticTrainingData",
    "TemperatureScaler",
    "TextNormalizer",
    "ThroughputBenchmark",
    "ThroughputResult",
    "ThroughputRunner",
    "TokenSpace",
    "TrainableModel",
    "TrainingData",
    "TrainingDataError",
    "TrainingDataStore",
    "TrainingExample",
    "TrainingLocationSettings",
    "TrainingOutcome",
    "TrainingSettings",
    "UnknownEncoderError",
    "UnpinnedEncoderError",
    "ValidationEvaluator",
    "ValidationScorer",
    "ValidationSplitSettings",
    "verdict_quadratic_kappa",
]

_LAZY_LOADER = "EncoderLoader"
_LOADER_MODULE = "banhammer.models.encoder_loader"


def __getattr__(name: str) -> object:
    """Import `EncoderLoader` on first access (PEP 562)."""
    if name == _LAZY_LOADER:
        return getattr(import_module(_LOADER_MODULE), name)
    message = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(message)
