"""S7 evaluation: the metrics of the proposal, the cluster bootstrap, the slices and the report.

A library of pure code over NumPy arrays, with two stages: `PowerStage` runs the power simulation
(doc 4.4) and `ReportStage` writes the evaluation report. `pool_folds` pools the test sets of the
outer folds into one frame and `NoveltyLabeller` marks each held-out pair's cluster as new or seen
within its fold (D42). `parse_frame` turns the predictions of one model on the evaluation pairs
into `EvaluationData`; `MetricSuite` computes the metrics, weighted by the importance weight of
each pair that `attach_sampling` reads from the sampling table (D44), `ClusterBootstrap` puts
percentile intervals on them by resampling rulesets and then pairs, and `SliceEvaluator` does the
same for every slice. `EvaluationRunner` runs all of that on the per-fold predictions of several
models and returns an `EvaluationReport`. The power simulation draws synthetic pairs
(`SyntheticStudy`) and decides "detected" with that same bootstrap; `SyntheticPredictions` makes
synthetic predictions to run the report on before real ones exist. `evaluation` imports only
`core`.
"""

from banhammer.evaluation.bootstrap import ClusterBootstrap
from banhammer.evaluation.cluster_layout import ClusterLayout
from banhammer.evaluation.cluster_novelty import NoveltyLabeller
from banhammer.evaluation.constants import (
    EVALUATION_REPORT_FILE_NAME,
    EVALUATION_REPORT_SECTION,
    EVALUATION_SECTION,
    FOLD_DIR_TEMPLATE,
    POWER_METRICS_FILE_NAME,
    POWER_REPORT_FILE_NAME,
    PREDICTIONS_FILE_NAME,
    REPORT_METRICS_FILE_NAME,
    REPORT_STREAM,
    SAMPLING_FILE_NAME,
    SLICE_COLUMNS,
    SYNTHETIC_SECTION,
    SYNTHETIC_STREAM,
    Claim,
    ClusterNovelty,
    Column,
    DerivedColumn,
    Dialect,
    FairnessGroup,
    FoldColumn,
    HeadlineClass,
    IdentityGroup,
    Metric,
    OptionalColumn,
    SamplingColumn,
    SliceColumn,
    Split,
    Sweep,
    Weighting,
)
from banhammer.evaluation.errors import (
    AmbiguousUnitError,
    EmptyEvaluationError,
    EvaluationError,
    FoldPoolingError,
    InvalidFrameError,
    MisalignedModelsError,
    PredictionFileError,
    UndefinedIntervalError,
    UnknownModelError,
)
from banhammer.evaluation.evaluation_data import EvaluationData, MetricInputs
from banhammer.evaluation.evaluation_runner import EvaluationRunner
from banhammer.evaluation.fold_pooling import pool_folds
from banhammer.evaluation.frame_parser import parse_frame
from banhammer.evaluation.metric_suite import MetricSuite
from banhammer.evaluation.metrics import weighted_kappa
from banhammer.evaluation.power_analysis import PowerAnalysis
from banhammer.evaluation.power_outcomes import ClusteredOutcomes, PairClusters
from banhammer.evaluation.power_records import (
    ClaimPower,
    PowerReport,
    RequiredSize,
    SweepPoint,
    SweepResult,
)
from banhammer.evaluation.power_settings import (
    BootstrapShape,
    ClusterCorrelation,
    EffectSizes,
    PowerGrid,
    PowerSettings,
    Stratum,
    StudyDesign,
)
from banhammer.evaluation.power_simulator import DesignSimulator
from banhammer.evaluation.power_stage import PowerStage
from banhammer.evaluation.power_study import SyntheticStudy
from banhammer.evaluation.power_suite import DecisionMetricSuite
from banhammer.evaluation.prediction_store import PredictionStore
from banhammer.evaluation.records import (
    BootstrapResult,
    MetricInterval,
    ModelEstimate,
    ModelPair,
    PairedDifference,
    SliceReport,
    SliceResult,
)
from banhammer.evaluation.report_records import (
    CalibrationBin,
    ClassResult,
    EvaluationReport,
    FoldNovelty,
    GroupFairness,
    ModelCalibration,
    ModelHeadline,
    SourceSummary,
    WeightingSummary,
)
from banhammer.evaluation.report_settings import ComparisonSettings, EvaluationReportSettings
from banhammer.evaluation.report_stage import ReportStage
from banhammer.evaluation.sampling import attach_sampling
from banhammer.evaluation.settings import EvaluationSettings
from banhammer.evaluation.slices import SliceEvaluator
from banhammer.evaluation.stratified_draw import StratifiedDraw
from banhammer.evaluation.synthetic_predictions import SyntheticEvaluation, SyntheticPredictions
from banhammer.evaluation.synthetic_settings import (
    SyntheticModel,
    SyntheticSettings,
    SyntheticSource,
)
from banhammer.evaluation.synthetic_writer import SyntheticWriter

__all__ = [
    "EVALUATION_REPORT_FILE_NAME",
    "EVALUATION_REPORT_SECTION",
    "EVALUATION_SECTION",
    "FOLD_DIR_TEMPLATE",
    "POWER_METRICS_FILE_NAME",
    "POWER_REPORT_FILE_NAME",
    "PREDICTIONS_FILE_NAME",
    "REPORT_METRICS_FILE_NAME",
    "REPORT_STREAM",
    "SAMPLING_FILE_NAME",
    "SLICE_COLUMNS",
    "SYNTHETIC_SECTION",
    "SYNTHETIC_STREAM",
    "AmbiguousUnitError",
    "BootstrapResult",
    "BootstrapShape",
    "CalibrationBin",
    "Claim",
    "ClaimPower",
    "ClassResult",
    "ClusterBootstrap",
    "ClusterCorrelation",
    "ClusterLayout",
    "ClusterNovelty",
    "ClusteredOutcomes",
    "Column",
    "ComparisonSettings",
    "DecisionMetricSuite",
    "DerivedColumn",
    "DesignSimulator",
    "Dialect",
    "EffectSizes",
    "EmptyEvaluationError",
    "EvaluationData",
    "EvaluationError",
    "EvaluationReport",
    "EvaluationReportSettings",
    "EvaluationRunner",
    "EvaluationSettings",
    "FairnessGroup",
    "FoldColumn",
    "FoldNovelty",
    "FoldPoolingError",
    "GroupFairness",
    "HeadlineClass",
    "IdentityGroup",
    "InvalidFrameError",
    "Metric",
    "MetricInputs",
    "MetricInterval",
    "MetricSuite",
    "MisalignedModelsError",
    "ModelCalibration",
    "ModelEstimate",
    "ModelHeadline",
    "ModelPair",
    "NoveltyLabeller",
    "OptionalColumn",
    "PairClusters",
    "PairedDifference",
    "PowerAnalysis",
    "PowerGrid",
    "PowerReport",
    "PowerSettings",
    "PowerStage",
    "PredictionFileError",
    "PredictionStore",
    "ReportStage",
    "RequiredSize",
    "SamplingColumn",
    "SliceColumn",
    "SliceEvaluator",
    "SliceReport",
    "SliceResult",
    "SourceSummary",
    "Split",
    "StratifiedDraw",
    "Stratum",
    "StudyDesign",
    "Sweep",
    "SweepPoint",
    "SweepResult",
    "SyntheticEvaluation",
    "SyntheticModel",
    "SyntheticPredictions",
    "SyntheticSettings",
    "SyntheticSource",
    "SyntheticStudy",
    "SyntheticWriter",
    "UndefinedIntervalError",
    "UnknownModelError",
    "Weighting",
    "WeightingSummary",
    "attach_sampling",
    "parse_frame",
    "pool_folds",
    "weighted_kappa",
]
