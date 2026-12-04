"""Records of the evaluation report: headline verdict results, fairness, calibration, weighting."""

from banhammer.evaluation.constants import FairnessGroup, HeadlineClass
from banhammer.evaluation.records import MetricInterval, Record, SliceReport


class ClassResult(Record):
    """Precision, recall and F1 of one headline class, with how many pairs it rests on.

    `n_gold` and `n_predicted` are plain counts of pairs, not weights, so a reader sees how few
    items a class has (V3 will have a few dozen, D44). Each metric carries its bootstrap interval.
    """

    verdict_class: HeadlineClass
    n_gold: int
    n_predicted: int
    precision: MetricInterval
    recall: MetricInterval
    f1: MetricInterval


class ModelHeadline(Record):
    """The headline verdict results of one model (D44, section 5).

    The gate classes are V0, V1 and V2-or-higher (V2 and V3 merged); V3 is reported alone, with
    its wide interval. `macro_f1` is the macro-F1 over the three gate classes.
    """

    model: str
    accuracy: MetricInterval
    verdict_qwk: MetricInterval
    macro_f1: MetricInterval
    gate_classes: tuple[ClassResult, ...]
    v3: ClassResult


class GroupFairness(Record):
    """The false-positive-rate gap of one fairness slice of one model, with its group sizes.

    `n_exposed` and `n_reference` count the gold-V0 pairs of the exposed group (identity mention,
    AAE) and of the reference group (neutral, SAE): a gap needs both. The gap is the rate of the
    exposed group minus that of the reference group (proposal 7.3, equation 2).
    """

    model: str
    group: FairnessGroup
    gap: MetricInterval
    n_exposed: int
    n_reference: int


class CalibrationBin(Record):
    """One equal-width confidence bin `(lower, upper]` of the reliability table.

    `weight_share` is the share of the (weighted) scored pairs in the bin; the mean confidence
    and the accuracy are `None` for an empty bin.
    """

    lower: float
    upper: float
    n_pairs: int
    weight_share: float
    mean_confidence: float | None
    accuracy: float | None


class ModelCalibration(Record):
    """The calibration of one model: ECE and Brier score with intervals, and the reliability bins.

    The probabilities are those of the predictions frame, which must be the final ones: ECE after
    the temperature scaling of D9 when the model applies it. `n_scored` counts the pairs that
    carry probabilities.
    """

    model: str
    n_scored: int
    ece: MetricInterval
    brier: MetricInterval
    bins: tuple[CalibrationBin, ...]


class SourceSummary(Record):
    """How many pairs one source holds and what share of the total weight they carry."""

    source: str
    n_pairs: int
    weight_share: float


class WeightingSummary(Record):
    """Whether the evaluation is importance-weighted, and what the weights do to its precision.

    `effective_sample_size` is Kish's `(sum w)^2 / sum w^2`: the number of equally weighted pairs
    that would carry as much information. `sources` is empty without a source column.
    """

    weighted: bool
    effective_sample_size: float
    sources: tuple[SourceSummary, ...]


class FoldNovelty(Record):
    """The held-out pairs of one outer fold whose gold rule is on a new cluster (D42)."""

    fold: int
    n_new_cluster_pairs: int


class EvaluationReport(Record):
    """The evaluation of the pooled test predictions of every outer fold (D42).

    `slices` holds the bootstrap of the whole set (its first entry) and of every slice, with the
    paired differences of the requested comparisons. The other sections read their intervals off
    it: `headline`, `fairness` and `calibration` are views of the whole-set result with the counts
    that tell how much each rests on. `n_pairs` counts the pooled pairs once.
    """

    folds: tuple[int, ...]
    models: tuple[str, ...]
    n_pairs: int
    weighting: WeightingSummary
    new_cluster_pairs: tuple[FoldNovelty, ...]
    slices: SliceReport
    headline: tuple[ModelHeadline, ...]
    fairness: tuple[GroupFairness, ...]
    calibration: tuple[ModelCalibration, ...]
