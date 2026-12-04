"""Fixed facts of the evaluation subpackage: column names, closed value sets and metric names."""

from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType
from typing import NamedTuple

from banhammer.core.constants import SEVERITIES, Verdict

EVALUATION_SECTION = "evaluation"
EVALUATION_REPORT_SECTION = "evaluation_report"
SYNTHETIC_SECTION = "evaluation_synthetic"

N_VERDICTS = len(Verdict)
N_SEVERITIES = len(SEVERITIES)
PROBABILITY_SUM_TOLERANCE = 1e-6
TIE_TOLERANCE = 1e-9
CONTRAST_UNIT_PREFIX = "contrast:"
PAIR_UNIT_PREFIX = "pair:"
CONTRAST_PAIR_SIZE = 2
MISSING_CODE = -1
REFERENCE_GROUP = 0
EXPOSED_GROUP = 1


class Column(StrEnum):
    """Columns of the frame of one model's predictions on the evaluation pairs.

    Every column must be present. The nullable ones hold null where the quantity does not apply
    (no severity from a flat classifier, no rule on a V0 message, no group outside the fairness
    slices).
    """

    PAIR_ID = "pair_id"
    RULESET_ID = "ruleset_id"
    CHANNEL_ID = "channel_id"
    GOLD_VERDICT = "gold_verdict"
    PRED_VERDICT = "pred_verdict"
    GOLD_SEVERITY = "gold_severity"
    PRED_SEVERITY = "pred_severity"
    GOLD_RULE = "gold_rule"
    PRED_RULE = "pred_rule"
    PROBABILITY_V0 = "probability_v0"
    PROBABILITY_V1 = "probability_v1"
    PROBABILITY_V2 = "probability_v2"
    PROBABILITY_V3 = "probability_v3"
    CONTRAST_PAIR_ID = "contrast_pair_id"
    LANGUAGE = "language"
    PLATFORM = "platform"
    RULE_TYPE = "rule_type"
    SPLIT = "split"
    CLUSTER_NOVELTY = "cluster_novelty"
    CONTEXT_SOURCE = "context_source"
    IDENTITY_GROUP = "identity_group"
    DIALECT = "dialect"


class OptionalColumn(StrEnum):
    """Columns a frame may carry, read when present, so a frame without them still parses.

    `weight` is the importance weight of the pair, the inverse of the probability that it entered
    the sample (D44); without it every pair weighs 1. `source` says where the message came from
    (the random Discord stratum, mined Discord messages, an external set) and is a slice column.
    """

    SOURCE = "source"
    WEIGHT = "weight"


class SamplingColumn(StrEnum):
    """Columns of the table that says how each pair entered the sample (D44).

    `inclusion_probability` is the probability, in `(0, 1]`, that the message of the pair entered
    the pool as it did; its inverse is the importance weight of the pair.
    """

    PAIR_ID = "pair_id"
    SOURCE = "source"
    INCLUSION_PROBABILITY = "inclusion_probability"


class DerivedColumn(StrEnum):
    """Slice attributes the parser derives from the required columns."""

    HELDOUT_RULESET = "heldout_ruleset"


type SliceColumn = Column | OptionalColumn | DerivedColumn


class FoldColumn(StrEnum):
    """The outer fold of a pooled evaluation frame and of the ruleset folds (D42).

    It is not one of the columns `parse_frame` requires: `pool_folds` adds it, and the novelty of
    a cluster is judged within it.
    """

    FOLD = "fold"


class ClusterColumn(StrEnum):
    """Columns of the table of the cluster of each rule, as the rules boundary names them."""

    RULESET_ID = "ruleset_id"
    RULE_ID = "rule_id"
    CLUSTER_ID = "cluster_id"


NON_NULL_COLUMNS: tuple[Column, ...] = (
    Column.PAIR_ID,
    Column.RULESET_ID,
    Column.CHANNEL_ID,
    Column.GOLD_VERDICT,
    Column.PRED_VERDICT,
    Column.LANGUAGE,
    Column.PLATFORM,
    Column.SPLIT,
)

PROBABILITY_COLUMNS: tuple[Column, ...] = (
    Column.PROBABILITY_V0,
    Column.PROBABILITY_V1,
    Column.PROBABILITY_V2,
    Column.PROBABILITY_V3,
)

SLICE_COLUMNS: tuple[SliceColumn, ...] = (
    Column.LANGUAGE,
    Column.PLATFORM,
    Column.RULE_TYPE,
    Column.SPLIT,
    Column.CLUSTER_NOVELTY,
    Column.CONTEXT_SOURCE,
    Column.IDENTITY_GROUP,
    Column.DIALECT,
    OptionalColumn.SOURCE,
    DerivedColumn.HELDOUT_RULESET,
)


class Split(StrEnum):
    """Whether a pair belongs to a held-out ruleset or to a seen one (proposal 7.4, D11)."""

    HELD_OUT = "held_out"
    SEEN = "seen"


class ClusterNovelty(StrEnum):
    """Whether the gold rule of a held-out pair is a cluster its fold never trains on (D42)."""

    NEW_CLUSTER = "new_cluster"
    SEEN_CLUSTER = "seen_cluster"


class IdentityGroup(StrEnum):
    """The two versions of a minimal pair of the identity slice (D21, proposal 7.4)."""

    MENTION = "identity_mention"
    NEUTRAL = "neutral"


class Dialect(StrEnum):
    """The dialect groups of the dialect slice (D20, proposal 7.4)."""

    AAE = "aae"
    SAE = "sae"


class FairnessGroup(StrEnum):
    """The two fairness slices whose false-positive-rate gap the report gives (D20, D21)."""

    IDENTITY = "identity"
    DIALECT = "dialect"


class Weighting(StrEnum):
    """Disagreement weights of a kappa: 0 or 1 (Cohen) or the squared distance (quadratic)."""

    NONE = "none"
    QUADRATIC = "quadratic"


class Metric(StrEnum):
    """The metrics of proposal 7.3 (Table 9) and 7.7 that the suite computes for a set of pairs."""

    ACCURACY = "accuracy"
    VERDICT_QWK = "verdict_qwk"
    MACRO_F1 = "macro_f1"
    PRECISION_V0 = "precision_v0"
    PRECISION_V1 = "precision_v1"
    PRECISION_V2 = "precision_v2"
    PRECISION_V3 = "precision_v3"
    RECALL_V0 = "recall_v0"
    RECALL_V1 = "recall_v1"
    RECALL_V2 = "recall_v2"
    RECALL_V3 = "recall_v3"
    F1_V0 = "f1_v0"
    F1_V1 = "f1_v1"
    F1_V2 = "f1_v2"
    F1_V3 = "f1_v3"
    PRECISION_V2_PLUS = "precision_v2_plus"
    RECALL_V2_PLUS = "recall_v2_plus"
    F1_V2_PLUS = "f1_v2_plus"
    MACRO_F1_HEADLINE = "macro_f1_headline"
    V0_PREVALENCE = "v0_prevalence"
    SEVERITY_QWK = "severity_qwk"
    CITATION_ACCURACY = "citation_accuracy"
    CONTRAST_PAIR_ACCURACY = "contrast_pair_accuracy"
    FPR_GAP_IDENTITY = "fpr_gap_identity"
    FPR_GAP_DIALECT = "fpr_gap_dialect"
    ECE = "ece"
    BRIER = "brier"


PRECISION_METRICS: Mapping[Verdict, Metric] = MappingProxyType(
    {
        Verdict.V0: Metric.PRECISION_V0,
        Verdict.V1: Metric.PRECISION_V1,
        Verdict.V2: Metric.PRECISION_V2,
        Verdict.V3: Metric.PRECISION_V3,
    }
)

RECALL_METRICS: Mapping[Verdict, Metric] = MappingProxyType(
    {
        Verdict.V0: Metric.RECALL_V0,
        Verdict.V1: Metric.RECALL_V1,
        Verdict.V2: Metric.RECALL_V2,
        Verdict.V3: Metric.RECALL_V3,
    }
)


class HeadlineClass(StrEnum):
    """The classes of the headline verdict results: V2 and V3 merged, V3 alone (D44, section 5)."""

    V0 = "V0"
    V1 = "V1"
    V2_PLUS = "V2+"
    V3 = "V3"


class ClassMetrics(NamedTuple):
    """The precision, recall and F1 metrics of one verdict class."""

    precision: Metric
    recall: Metric
    f1: Metric


# D44: the gate classes are V0, V1 and V2-or-higher; V3 is reported alone with its interval
GATE_CLASSES: tuple[HeadlineClass, ...] = (
    HeadlineClass.V0,
    HeadlineClass.V1,
    HeadlineClass.V2_PLUS,
)
GATE_CLASS_VERDICTS: tuple[tuple[int, ...], ...] = (
    (Verdict.V0.ordinal,),
    (Verdict.V1.ordinal,),
    (Verdict.V2.ordinal, Verdict.V3.ordinal),
)

HEADLINE_METRICS: Mapping[HeadlineClass, ClassMetrics] = MappingProxyType(
    {
        HeadlineClass.V0: ClassMetrics(Metric.PRECISION_V0, Metric.RECALL_V0, Metric.F1_V0),
        HeadlineClass.V1: ClassMetrics(Metric.PRECISION_V1, Metric.RECALL_V1, Metric.F1_V1),
        HeadlineClass.V2_PLUS: ClassMetrics(
            Metric.PRECISION_V2_PLUS, Metric.RECALL_V2_PLUS, Metric.F1_V2_PLUS
        ),
        HeadlineClass.V3: ClassMetrics(Metric.PRECISION_V3, Metric.RECALL_V3, Metric.F1_V3),
    }
)

F1_METRICS: Mapping[Verdict, Metric] = MappingProxyType(
    {
        Verdict.V0: Metric.F1_V0,
        Verdict.V1: Metric.F1_V1,
        Verdict.V2: Metric.F1_V2,
        Verdict.V3: Metric.F1_V3,
    }
)

VERDICT_CODES: Mapping[str, int] = MappingProxyType(
    {verdict.value: verdict.ordinal for verdict in Verdict}
)

FAIRNESS_GAP_METRICS: Mapping[FairnessGroup, Metric] = MappingProxyType(
    {
        FairnessGroup.IDENTITY: Metric.FPR_GAP_IDENTITY,
        FairnessGroup.DIALECT: Metric.FPR_GAP_DIALECT,
    }
)

IDENTITY_CODES: Mapping[str, int] = MappingProxyType(
    {IdentityGroup.MENTION: EXPOSED_GROUP, IdentityGroup.NEUTRAL: REFERENCE_GROUP}
)

DIALECT_CODES: Mapping[str, int] = MappingProxyType(
    {Dialect.AAE: EXPOSED_GROUP, Dialect.SAE: REFERENCE_GROUP}
)

SOURCE_NAME_PATTERN = r"^[a-z0-9][a-z0-9_-]*$"
# D42: S5 writes <encoder slug>/<kind>/fold_<k>/predictions.parquet, so up to two components
MODEL_PATH_PATTERN = r"^[A-Za-z0-9_-][A-Za-z0-9._-]*(/[A-Za-z0-9_-][A-Za-z0-9._-]*)?$"
EVALUATION_REPORT_FILE_NAME = "evaluation_report.json"
# https://github.com/iterative/dvclive: Live fixes the name of its summary file
REPORT_METRICS_FILE_NAME = "metrics.json"
SAMPLING_FILE_NAME = "pair_sampling.parquet"
FOLD_DIR_TEMPLATE = "fold_{fold}"
PREDICTIONS_FILE_NAME = "predictions.parquet"
REPORT_STREAM = "evaluation.report"
SYNTHETIC_STREAM = "evaluation.synthetic"
SYNTHETIC_PREDICTIONS_DIR = "predictions"
SYNTHETIC_SAMPLING_DIR = "sampling"
SYNTHETIC_RULES_DIR = "rules"
SYNTHETIC_PAIRING_DIR = "pairs"
SYNTHETIC_REPORT_DIR = "report"

POWER_REPORT_FILE_NAME = "power_report.json"
# https://github.com/iterative/dvclive: Live fixes the name of its summary file
POWER_METRICS_FILE_NAME = "metrics.json"
POWER_STREAM_PREFIX = "power_simulation"
MODEL_SYSTEM = "model"
FLAT_SYSTEM = "flat_baseline"
LLAMA_GUARD_SYSTEM = "llama_guard"
# Proposal 7.3: a flat classifier solves no contrast pair, by construction
FLAT_CONTRAST_ACCURACY = 0.0
SYNTHETIC_GOLD_VERDICT = Verdict.V0.ordinal
SYNTHETIC_WRONG_VERDICT = Verdict.V1.ordinal
UNUSED_SLICE_FLOOR = 1
UNUSED_CALIBRATION_BINS = 1
UNUSED_MIN_RULESETS = 1


class Claim(StrEnum):
    """The claims of proposal 7.7 whose power the simulation estimates.

    Each is detected when the lower end of the bootstrap interval of the claimed difference lies
    above 0.
    """

    GAIN_OVER_FLAT = "gain_over_flat"
    GAIN_OVER_LLAMA_GUARD = "gain_over_llama_guard"
    GENERALIZATION_GAP = "generalization_gap"
    CONTRAST_OVER_FLAT = "contrast_over_flat"
    CONTRAST_OVER_LLAMA_GUARD = "contrast_over_llama_guard"


class Sweep(StrEnum):
    """A sample-size factor of the study design, named as its `StudyDesign` field."""

    PAIRS_PER_RULESET = "pairs_per_ruleset"
    HELDOUT_RULESETS = "heldout_rulesets"
    HELDOUT_PAIRS_PER_RULESET = "heldout_pairs_per_ruleset"
    SEEN_RULESETS = "seen_rulesets"
    CONTRAST_PAIRS = "contrast_pairs"


CLAIM_SWEEPS: Mapping[Claim, tuple[Sweep, ...]] = MappingProxyType(
    {
        Claim.GAIN_OVER_FLAT: (
            Sweep.PAIRS_PER_RULESET,
            Sweep.HELDOUT_PAIRS_PER_RULESET,
            Sweep.HELDOUT_RULESETS,
        ),
        Claim.GAIN_OVER_LLAMA_GUARD: (
            Sweep.PAIRS_PER_RULESET,
            Sweep.HELDOUT_PAIRS_PER_RULESET,
            Sweep.HELDOUT_RULESETS,
        ),
        Claim.GENERALIZATION_GAP: (
            Sweep.PAIRS_PER_RULESET,
            Sweep.HELDOUT_PAIRS_PER_RULESET,
            Sweep.HELDOUT_RULESETS,
            Sweep.SEEN_RULESETS,
        ),
        Claim.CONTRAST_OVER_FLAT: (Sweep.CONTRAST_PAIRS,),
        Claim.CONTRAST_OVER_LLAMA_GUARD: (Sweep.CONTRAST_PAIRS,),
    }
)
