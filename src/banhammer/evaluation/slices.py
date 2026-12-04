"""Per-slice evaluation: the same metrics and intervals on the pairs of each slice value (D22)."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from banhammer.evaluation.bootstrap import ClusterBootstrap
from banhammer.evaluation.constants import SLICE_COLUMNS, SliceColumn
from banhammer.evaluation.errors import EmptyEvaluationError
from banhammer.evaluation.evaluation_data import EvaluationData
from banhammer.evaluation.metrics import BoolArray
from banhammer.evaluation.records import ModelPair, SliceReport, SliceResult
from banhammer.evaluation.settings import EvaluationSettings


@dataclass(frozen=True)
class SliceSelection:
    """The pairs of one slice: `column` equal to `value`, or all pairs when both are `None`."""

    column: SliceColumn | None
    value: str | None
    mask: BoolArray


class SliceEvaluator:
    """Runs the cluster bootstrap on all pairs and on each value of each slice column.

    The slice columns are language, platform, rule type, held-out against seen rulesets, new
    against seen rule clusters, with or without a parent, and the identity and dialect groups of
    the fairness slices (proposal 7.4, D20, D21), then the source of the message when the frame
    has one (D44) and each held-out ruleset on its own (D42). A pair with a null in a column is
    in none of that column's slices. The size of every slice is in its record, and a slice below
    the minimum, in pairs or in effective sample size (Kish, of the importance weights), is
    `too_small` and not computed.
    """

    def __init__(self, settings: EvaluationSettings, bootstrap: ClusterBootstrap) -> None:
        """Take the minimum slice size and the bootstrap that computes each slice."""
        self._min_slice_size = settings.min_slice_size
        self._bootstrap = bootstrap

    def evaluate(
        self,
        models: Mapping[str, EvaluationData],
        rng: np.random.Generator,
        comparisons: Sequence[ModelPair] = (),
    ) -> SliceReport:
        """The bootstrap of every slice, the whole set first.

        The slices are read from the first model; the models share the same pairs, which the
        bootstrap checks.

        Raises:
            EmptyEvaluationError: There are no models.
        """
        if not models:
            message = "no models to evaluate"
            raise EmptyEvaluationError(message)
        reference = next(iter(models.values()))
        slices = tuple(
            self._slice(models, selection, rng, comparisons)
            for selection in self._selections(reference)
        )
        return SliceReport(min_slice_size=self._min_slice_size, slices=slices)

    def _slice(
        self,
        models: Mapping[str, EvaluationData],
        selection: SliceSelection,
        rng: np.random.Generator,
        comparisons: Sequence[ModelPair],
    ) -> SliceResult:
        selected = {name: data.select(selection.mask) for name, data in models.items()}
        reference = next(iter(selected.values()))
        too_small = min(reference.size, reference.effective_sample_size) < self._min_slice_size
        return SliceResult(
            column=selection.column,
            value=selection.value,
            n_pairs=reference.size,
            effective_sample_size=reference.effective_sample_size,
            n_rulesets=reference.n_rulesets,
            n_contrast_channels=reference.n_contrast_channels,
            too_small=too_small,
            result=None if too_small else self._bootstrap.run(selected, rng, comparisons),
        )

    @staticmethod
    def _selections(data: EvaluationData) -> Iterator[SliceSelection]:
        yield SliceSelection(None, None, np.ones(data.size, dtype=np.bool_))
        for column in SLICE_COLUMNS:
            if column not in data.attributes:
                continue
            values = data.attributes[column]
            for value in sorted({str(item) for item in values if item is not None}):
                yield SliceSelection(column, value, values == value)
