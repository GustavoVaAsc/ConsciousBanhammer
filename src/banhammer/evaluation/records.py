"""Records the evaluation returns: metrics with intervals, paired differences, and slices (H8)."""

from typing import Self

from pydantic import BaseModel, ConfigDict, model_validator

from banhammer.evaluation.constants import Metric


class Record(BaseModel):
    """Base of the evaluation records: frozen and with no unknown fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class MetricInterval(Record):
    """One metric of one model, or of the difference of two models, with its percentile interval.

    `estimate` is the metric on the pairs as they are, not the mean of the resamples. The bounds
    and `estimate` are `None` where the metric is undefined; `n_defined` is the number of
    resamples in which it was defined, `defined_share` that number over all resamples, and
    the bounds come from those resamples. A share well below 1 says the interval rests on few
    draws.
    """

    metric: Metric
    estimate: float | None
    lower: float | None
    upper: float | None
    n_defined: int
    defined_share: float


class ModelPair(Record):
    """Two models whose difference (`first` minus `second`) is to be bootstrapped."""

    first: str
    second: str


class ModelEstimate(Record):
    """Every metric of one model, each with its interval."""

    model: str
    metrics: tuple[MetricInterval, ...]


class PairedDifference(Record):
    """Every metric of `first` minus the same metric of `second`, on the same resamples."""

    pair: ModelPair
    metrics: tuple[MetricInterval, ...]


class BootstrapResult(Record):
    """The cluster bootstrap of a set of pairs: the models, their paired differences, the sizes.

    `n_rulesets` counts the rulesets of the ordinary pairs only, and `few_rulesets` is true when
    they are fewer than `evaluation.min_rulesets`: the intervals are computed but rest on too few
    clusters to be trusted. The contrast pairs are clustered by channel, not by ruleset, so
    `n_contrast_channels` counts the channels of that stratum separately; it is 0 without contrast
    pairs. `channel_level` says whether channels were a level of the draw.
    """

    n_pairs: int
    n_rulesets: int
    n_contrast_channels: int
    few_rulesets: bool
    channel_level: bool
    n_resamples: int
    confidence_level: float
    models: tuple[ModelEstimate, ...]
    differences: tuple[PairedDifference, ...]


class SliceResult(Record):
    """One slice: the pairs where `column` equals `value`, or all pairs when `column` is `None`.

    A slice smaller than the minimum is `too_small` and has no `result`: it is reported with its
    size and not computed. The minimum applies to the pairs and to `effective_sample_size`, Kish's
    `(sum w)^2 / sum w^2` of their importance weights, so a slice whose weight sits on a few pairs
    is not computed however many pairs it has. `n_rulesets` and `n_contrast_channels` say how many
    clusters of each stratum the interval rests on (see `BootstrapResult`).
    """

    column: str | None
    value: str | None
    n_pairs: int
    effective_sample_size: float
    n_rulesets: int
    n_contrast_channels: int
    too_small: bool
    result: BootstrapResult | None

    @model_validator(mode="after")
    def result_is_missing_exactly_when_too_small(self) -> Self:
        """A slice has a result unless it is too small."""
        if self.too_small != (self.result is None):
            message = "a slice has a result exactly when it is not too small"
            raise ValueError(message)
        return self


class SliceReport(Record):
    """The whole-set result followed by one result per value of every slice column."""

    min_slice_size: int
    slices: tuple[SliceResult, ...]
