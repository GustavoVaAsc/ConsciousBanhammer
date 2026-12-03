"""The cluster bootstrap of D22 (doc 7.3, proposal 7.6): percentile intervals and differences."""

from collections.abc import Mapping, Sequence

import numpy as np

from banhammer.evaluation.constants import Metric
from banhammer.evaluation.errors import (
    EmptyEvaluationError,
    MisalignedModelsError,
    UnknownModelError,
)
from banhammer.evaluation.evaluation_data import EvaluationData, MetricInputs
from banhammer.evaluation.metric_suite import MetricSuite
from banhammer.evaluation.metrics import FloatArray
from banhammer.evaluation.records import (
    BootstrapResult,
    MetricInterval,
    ModelEstimate,
    ModelPair,
    PairedDifference,
)
from banhammer.evaluation.settings import EvaluationSettings
from banhammer.evaluation.stratified_draw import StratifiedDraw


class ClusterBootstrap:
    """Resamples the clusters of the pairs and reads percentile intervals off the draws.

    A draw is stratified (`StratifiedDraw`): ordinary pairs by ruleset, then channel (optional),
    then pair, and contrast pairs by channel, then pair. Every model is scored on the same
    draws, so the difference of two models is paired. The generator is given by the caller
    (H12): the same generator state, settings and data always give the same result.
    """

    def __init__(self, settings: EvaluationSettings, suite: MetricSuite) -> None:
        """Take the number of resamples and the confidence level, and the metrics to compute."""
        self._settings = settings
        self._suite = suite

    def run(
        self,
        models: Mapping[str, EvaluationData],
        rng: np.random.Generator,
        comparisons: Sequence[ModelPair] = (),
    ) -> BootstrapResult:
        """Every metric of every model with an interval, and the difference of each comparison.

        Args:
            models: The predictions of each model by name, on the same pairs in the same order.
            rng: The generator that draws the resamples.
            comparisons: The pairs of models whose difference (first minus second) is wanted.

        Raises:
            EmptyEvaluationError: There are no models or no pairs.
            MisalignedModelsError: The models do not share the same pairs in the same order.
            UnknownModelError: A comparison names a model not in `models`, or twice the same.
        """
        self._check(models, comparisons)
        models = {name: data.with_complete_contrast_pairs_only() for name, data in models.items()}
        reference = next(iter(models.values()))
        draw = StratifiedDraw(reference, channel_level=self._settings.channel_level)
        points = {name: self._vector(data.inputs) for name, data in models.items()}
        draws = self._draws(models, draw, rng)
        return BootstrapResult(
            n_pairs=reference.size,
            n_rulesets=reference.n_rulesets,
            n_contrast_channels=reference.n_contrast_channels,
            few_rulesets=reference.n_rulesets < self._settings.min_rulesets,
            channel_level=self._settings.channel_level,
            n_resamples=self._settings.n_resamples,
            confidence_level=self._settings.confidence_level,
            models=tuple(
                ModelEstimate(model=name, metrics=self._intervals(points[name], draws[name]))
                for name in models
            ),
            differences=tuple(
                PairedDifference(
                    pair=pair,
                    metrics=self._intervals(
                        points[pair.first] - points[pair.second],
                        draws[pair.first] - draws[pair.second],
                    ),
                )
                for pair in comparisons
            ),
        )

    @staticmethod
    def _check(models: Mapping[str, EvaluationData], comparisons: Sequence[ModelPair]) -> None:
        if not models:
            message = "no models to evaluate"
            raise EmptyEvaluationError(message)
        reference = next(iter(models.values()))
        if not reference.size:
            message = "no pairs to evaluate"
            raise EmptyEvaluationError(message)
        for name, data in models.items():
            if not data.aligned_with(reference):
                message = f"model '{name}' differs from the others in its pairs or gold labels"
                raise MisalignedModelsError(message)
        for pair in comparisons:
            if pair.first == pair.second or not {pair.first, pair.second} <= set(models):
                message = f"comparison '{pair.first}' against '{pair.second}' names no two models"
                raise UnknownModelError(message)

    def _draws(
        self,
        models: Mapping[str, EvaluationData],
        draw: StratifiedDraw,
        rng: np.random.Generator,
    ) -> dict[str, FloatArray]:
        draws = {name: np.empty((self._settings.n_resamples, len(Metric))) for name in models}
        for resample in range(self._settings.n_resamples):
            indices = draw.draw(rng)
            for name, data in models.items():
                draws[name][resample] = self._vector(data.inputs.take(indices))
        return draws

    def _vector(self, inputs: MetricInputs) -> FloatArray:
        return np.fromiter(
            self._suite.compute(inputs).values(), dtype=np.float64, count=len(Metric)
        )

    def _intervals(self, estimates: FloatArray, draws: FloatArray) -> tuple[MetricInterval, ...]:
        return tuple(
            self._interval(metric, estimate, draws[:, column])
            for column, (metric, estimate) in enumerate(zip(Metric, estimates, strict=True))
        )

    def _interval(self, metric: Metric, estimate: float, draws: FloatArray) -> MetricInterval:
        defined = draws[~np.isnan(draws)]
        tail = (1.0 - self._settings.confidence_level) / 2.0
        lower, upper = np.quantile(defined, [tail, 1.0 - tail]) if defined.size else (np.nan,) * 2
        return MetricInterval(
            metric=metric,
            estimate=_none_if_nan(estimate),
            lower=_none_if_nan(lower),
            upper=_none_if_nan(upper),
            n_defined=int(defined.size),
            defined_share=defined.size / self._settings.n_resamples,
        )


def _none_if_nan(value: float) -> float | None:
    return None if np.isnan(value) else float(value)
