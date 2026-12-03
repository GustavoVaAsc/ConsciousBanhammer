"""S7 evaluation: the metrics of the proposal, the cluster bootstrap and the slices (D9, D22).

A library of pure code over NumPy arrays, with one stage: `PowerStage` runs the power simulation
(doc 4.4) and writes its report. `pool_folds` pools the test sets of the outer folds into one
frame and `NoveltyLabeller` marks each held-out pair's cluster as new or seen within its fold
(D42). `parse_frame` turns the predictions of one model on the evaluation pairs into
`EvaluationData`; `MetricSuite` computes the metrics, `ClusterBootstrap`
puts percentile intervals on them by resampling rulesets and then pairs, and `SliceEvaluator` does
the same for every slice. The power simulation draws synthetic pairs (`SyntheticStudy`) and
decides "detected" with that same bootstrap. `evaluation` imports only `core`.
"""

from banhammer.evaluation.bootstrap import ClusterBootstrap
from banhammer.evaluation.cluster_layout import ClusterLayout
from banhammer.evaluation.cluster_novelty import NoveltyLabeller
from banhammer.evaluation.constants import (
    EVALUATION_SECTION,
    POWER_METRICS_FILE_NAME,
    POWER_REPORT_FILE_NAME,
    SLICE_COLUMNS,
    Claim,
    ClusterNovelty,
    Column,
    Dialect,
    IdentityGroup,
    Metric,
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
    UndefinedIntervalError,
    UnknownModelError,
)
from banhammer.evaluation.evaluation_data import EvaluationData, MetricInputs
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
from banhammer.evaluation.records import (
    BootstrapResult,
    MetricInterval,
    ModelEstimate,
    ModelPair,
    PairedDifference,
    SliceReport,
    SliceResult,
)
from banhammer.evaluation.settings import EvaluationSettings
from banhammer.evaluation.slices import SliceEvaluator
from banhammer.evaluation.stratified_draw import StratifiedDraw

__all__ = [
    "EVALUATION_SECTION",
    "POWER_METRICS_FILE_NAME",
    "POWER_REPORT_FILE_NAME",
    "SLICE_COLUMNS",
    "AmbiguousUnitError",
    "BootstrapResult",
    "BootstrapShape",
    "Claim",
    "ClaimPower",
    "ClusterBootstrap",
    "ClusterCorrelation",
    "ClusterLayout",
    "ClusterNovelty",
    "ClusteredOutcomes",
    "Column",
    "DecisionMetricSuite",
    "DesignSimulator",
    "Dialect",
    "EffectSizes",
    "EmptyEvaluationError",
    "EvaluationData",
    "EvaluationError",
    "EvaluationSettings",
    "FoldPoolingError",
    "IdentityGroup",
    "InvalidFrameError",
    "Metric",
    "MetricInputs",
    "MetricInterval",
    "MetricSuite",
    "MisalignedModelsError",
    "ModelEstimate",
    "ModelPair",
    "NoveltyLabeller",
    "PairClusters",
    "PairedDifference",
    "PowerAnalysis",
    "PowerGrid",
    "PowerReport",
    "PowerSettings",
    "PowerStage",
    "RequiredSize",
    "SliceEvaluator",
    "SliceReport",
    "SliceResult",
    "Split",
    "StratifiedDraw",
    "Stratum",
    "StudyDesign",
    "Sweep",
    "SweepPoint",
    "SweepResult",
    "SyntheticStudy",
    "UndefinedIntervalError",
    "UnknownModelError",
    "Weighting",
    "parse_frame",
    "pool_folds",
    "weighted_kappa",
]
