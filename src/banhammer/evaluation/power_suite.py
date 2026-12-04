"""The two metrics the power simulation decides on, without the others."""

from banhammer.evaluation.constants import UNUSED_CALIBRATION_BINS, Metric
from banhammer.evaluation.evaluation_data import MetricInputs
from banhammer.evaluation.metric_suite import MetricSuite
from banhammer.evaluation.metrics import accuracy, rate

NOT_COMPUTED = float("nan")


class DecisionMetricSuite(MetricSuite):
    """A `MetricSuite` that computes verdict accuracy and contrast-pair accuracy only.

    The claims of proposal 7.7 that the simulation decides are about those two. Each is the value
    `MetricSuite` gives, from the same formula, so the bootstrap intervals are identical; the
    others are `nan`, which saves over half the time of a resample. The bootstrap of a simulation
    is run thousands of times, the analysis once.
    """

    def __init__(self) -> None:
        """Take no settings: the calibration bins are not used."""
        super().__init__(calibration_bins=UNUSED_CALIBRATION_BINS)

    def compute(self, data: MetricInputs) -> dict[Metric, float]:
        """Accuracy and contrast-pair accuracy of `data`; every other metric is `nan`."""
        values = dict.fromkeys(Metric, NOT_COMPUTED)
        values[Metric.ACCURACY] = accuracy(data.true_verdict, data.pred_verdict, data.weights)
        member = data.contrast_member
        values[Metric.CONTRAST_PAIR_ACCURACY] = rate(
            data.contrast_solved[member], data.weights[member]
        )
        return values
