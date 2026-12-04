"""The arrays of one model's predictions on the evaluation pairs, the input of every metric."""

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from typing import Self

import numpy as np
import numpy.typing as npt

from banhammer.evaluation.constants import CONTRAST_PAIR_SIZE, SliceColumn
from banhammer.evaluation.metrics import BoolArray, FloatArray, IntArray, effective_sample_size

type ObjectArray = npt.NDArray[np.object_]


@dataclass(frozen=True)
class MetricInputs:
    """The arrays the metrics read, one entry per pair; the only ones a resample copies.

    Verdicts are the ordinals 0 to 3 and severities 0 to 3 (-1 where unknown). A `*_scored`
    mask says which pairs take part in that metric (a pair with no gold rule is not scored for
    rule citation). The group arrays hold -1 outside the fairness slice, 0 for the reference
    group and 1 for the exposed group. `contrast_member` marks the pairs of a complete contrast
    pair and `contrast_solved` is true when the contrast pair a pair belongs to has both
    verdicts right. `weights` are the importance weights of the pairs (D44), 1 where the sample
    is uniform: every rate, count and mean the metrics take is weighted by them.
    """

    true_verdict: IntArray
    pred_verdict: IntArray
    true_severity: IntArray
    pred_severity: IntArray
    severity_scored: BoolArray
    citation_scored: BoolArray
    citation_correct: BoolArray
    probabilities: FloatArray
    probability_scored: BoolArray
    contrast_member: BoolArray
    contrast_solved: BoolArray
    identity_group: IntArray
    dialect_group: IntArray
    weights: FloatArray

    @property
    def size(self) -> int:
        """The number of pairs."""
        return int(self.true_verdict.size)

    def take(self, indices: IntArray) -> Self:
        """The pairs at `indices`, in that order and with repeats."""
        return replace(
            self, **{field.name: getattr(self, field.name)[indices] for field in fields(self)}
        )


@dataclass(frozen=True)
class EvaluationData:
    """The metric inputs of the pairs of one model, with what the bootstrap and slices need.

    Built by `parse_frame`. `ruleset_codes` and `channel_codes` are the clusters of the
    bootstrap and `unit_codes` the units drawn within a cluster: a contrast pair is one unit
    and any other pair is its own. `gold_rules` and `attributes` hold the gold rule and the
    slice values, which no metric reads but which must agree between models.
    """

    pair_ids: ObjectArray
    ruleset_codes: IntArray
    channel_codes: IntArray
    unit_codes: IntArray
    gold_rules: ObjectArray
    attributes: Mapping[SliceColumn, ObjectArray]
    inputs: MetricInputs

    @property
    def size(self) -> int:
        """The number of pairs."""
        return int(self.pair_ids.size)

    @property
    def effective_sample_size(self) -> float:
        """Kish's effective sample size of the weights: the pairs, when they are all equal."""
        return effective_sample_size(self.inputs.weights)

    @property
    def n_rulesets(self) -> int:
        """The number of distinct rulesets among the ordinary pairs.

        A contrast pair has no single ruleset (proposal 4.5): its stratum is clustered by channel,
        so its rows do not count, and a lone member of a contrast pair, which the bootstrap treats
        as an ordinary pair, does.
        """
        ordinary = ~self.with_complete_contrast_pairs_only().inputs.contrast_member
        return int(np.unique(self.ruleset_codes[ordinary]).size)

    @property
    def n_contrast_channels(self) -> int:
        """The number of distinct channels among the complete contrast pairs."""
        member = self.with_complete_contrast_pairs_only().inputs.contrast_member
        return int(np.unique(self.channel_codes[member]).size)

    def take(self, indices: IntArray) -> Self:
        """The pairs at `indices`, in that order and with repeats."""
        return replace(
            self,
            pair_ids=self.pair_ids[indices],
            ruleset_codes=self.ruleset_codes[indices],
            channel_codes=self.channel_codes[indices],
            unit_codes=self.unit_codes[indices],
            gold_rules=self.gold_rules[indices],
            attributes={column: values[indices] for column, values in self.attributes.items()},
            inputs=self.inputs.take(indices),
        )

    def select(self, mask: BoolArray) -> Self:
        """The pairs where `mask` is true, in their order."""
        return self.take(np.flatnonzero(mask))

    def with_complete_contrast_pairs_only(self) -> Self:
        """The same pairs, where a contrast pair with a member missing no longer counts as one.

        A slice by a ruleset attribute can keep one member of a contrast pair and drop the
        other. The remaining member is then an ordinary pair, and contrast-pair accuracy is
        computed over the contrast pairs that are whole.
        """
        _, inverse, counts = np.unique(self.unit_codes, return_inverse=True, return_counts=True)
        whole = counts[inverse.reshape(-1)] == CONTRAST_PAIR_SIZE
        member = self.inputs.contrast_member & whole
        return replace(self, inputs=replace(self.inputs, contrast_member=member))

    def aligned_with(self, other: Self) -> bool:
        """Whether `other` has the same pairs, gold labels, groups and slice values as this.

        Two models can only be compared when they predict on the same pairs in the same order
        against the same gold; only the predictions may differ.
        """
        if self.attributes.keys() != other.attributes.keys():
            return False
        pairs = [
            (self.pair_ids, other.pair_ids),
            (self.ruleset_codes, other.ruleset_codes),
            (self.channel_codes, other.channel_codes),
            (self.unit_codes, other.unit_codes),
            (self.gold_rules, other.gold_rules),
            (self.inputs.true_verdict, other.inputs.true_verdict),
            (self.inputs.true_severity, other.inputs.true_severity),
            (self.inputs.citation_scored, other.inputs.citation_scored),
            (self.inputs.contrast_member, other.inputs.contrast_member),
            (self.inputs.identity_group, other.inputs.identity_group),
            (self.inputs.dialect_group, other.inputs.dialect_group),
            (self.inputs.weights, other.inputs.weights),
            *((values, other.attributes[column]) for column, values in self.attributes.items()),
        ]
        return all(np.array_equal(mine, theirs) for mine, theirs in pairs)
