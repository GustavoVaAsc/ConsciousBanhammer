"""The evaluation of the pooled test predictions of the outer folds: the report of S7 (D42, D44)."""

from collections.abc import Mapping, Sequence

import numpy as np
import polars as pl

from banhammer.evaluation.cluster_novelty import NoveltyLabeller
from banhammer.evaluation.errors import EmptyEvaluationError
from banhammer.evaluation.fold_pooling import pool_folds
from banhammer.evaluation.frame_parser import parse_frame
from banhammer.evaluation.records import ModelPair
from banhammer.evaluation.report_records import EvaluationReport, FoldNovelty
from banhammer.evaluation.report_sections import (
    calibration_result,
    fairness_results,
    headline_result,
    weighting_summary,
)
from banhammer.evaluation.sampling import attach_sampling
from banhammer.evaluation.settings import EvaluationSettings
from banhammer.evaluation.slices import SliceEvaluator


class EvaluationRunner:
    """Turns the per-fold test predictions of some models into one `EvaluationReport`.

    The test set of each outer fold is pooled (`pool_folds`), the novelty of each held-out pair's
    cluster is judged within its fold (`NoveltyLabeller`), and the sampling table, when there is
    one, gives each pair its source and importance weight (`attach_sampling`). The pooled frames
    are parsed, the whole set and every slice get the cluster bootstrap (`SliceEvaluator`), and
    the headline, fairness and calibration sections are read off the whole-set result. It reads
    and writes no file: frames in, a report out, and the generator comes from the caller (H12).
    """

    def __init__(
        self, settings: EvaluationSettings, labeller: NoveltyLabeller, slices: SliceEvaluator
    ) -> None:
        """Take the settings, the labeller of cluster novelty and the evaluator of the slices."""
        self._calibration_bins = settings.calibration_bins
        self._min_slice_size = settings.min_slice_size
        self._labeller = labeller
        self._slices = slices

    def run(
        self,
        predictions: Mapping[str, Mapping[int, pl.DataFrame]],
        rng: np.random.Generator,
        sampling: pl.DataFrame | None = None,
        comparisons: Sequence[ModelPair] = (),
    ) -> EvaluationReport:
        """The report of the models' predictions on the test set of each outer fold.

        Args:
            predictions: Each model's test-set predictions by fold number, in the frame of
                `parse_frame` (without `fold`, `weight` or `source`, which this adds).
            rng: The generator that draws the bootstrap resamples.
            sampling: The sampling table of D44, or `None` to weigh every pair 1.
            comparisons: The pairs of models whose difference (first minus second) is wanted.

        Raises:
            EmptyEvaluationError: There are no models, or fewer pairs than
                `evaluation.min_slice_size`.
            InvalidFrameError: A frame, the sampling table or the folds are invalid.
            FoldPoolingError: A model's folds cannot be pooled.
            MisalignedModelsError: The models do not predict on the same pairs.
        """
        if not predictions:
            message = "no models to evaluate"
            raise EmptyEvaluationError(message)
        labelled = {
            model: self._labeller.label(pool_folds(folds)) for model, folds in predictions.items()
        }
        data = {
            model: parse_frame(frame if sampling is None else attach_sampling(frame, sampling))
            for model, frame in labelled.items()
        }
        slices = self._slices.evaluate(data, rng, comparisons)
        whole = slices.slices[0].result
        if whole is None:
            message = (
                f"the {slices.slices[0].n_pairs} pooled pairs, of effective sample size "
                f"{slices.slices[0].effective_sample_size:.1f}, are fewer than "
                f"evaluation.min_slice_size = {self._min_slice_size}"
            )
            raise EmptyEvaluationError(message)
        estimates = {estimate.model: estimate for estimate in whole.models}
        first_model = next(iter(data))
        return EvaluationReport(
            folds=tuple(sorted(predictions[first_model])),
            models=tuple(data),
            n_pairs=data[first_model].size,
            weighting=weighting_summary(data[first_model]),
            new_cluster_pairs=self._new_cluster_pairs(labelled[first_model]),
            slices=slices,
            headline=tuple(headline_result(m, estimates[m], d) for m, d in data.items()),
            fairness=tuple(
                item for m, d in data.items() for item in fairness_results(m, estimates[m], d)
            ),
            calibration=tuple(
                calibration_result(m, estimates[m], d, self._calibration_bins)
                for m, d in data.items()
            ),
        )

    def _new_cluster_pairs(self, labelled: pl.DataFrame) -> tuple[FoldNovelty, ...]:
        counts = self._labeller.new_cluster_counts(labelled)
        return tuple(
            FoldNovelty(fold=fold, n_new_cluster_pairs=count) for fold, count in counts.items()
        )
