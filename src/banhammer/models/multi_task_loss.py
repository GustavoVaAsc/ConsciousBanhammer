"""The weighted loss L = l1 * BCE + l2 * CLM + l3 * CE (doc 6.1, D18)."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from banhammer.models.batching import BatchTargets
from banhammer.models.errors import InvalidBatchError
from banhammer.models.ordinal import CumulativeLinkLoss
from banhammer.models.outputs import LossBreakdown
from banhammer.models.settings import LossWeights
from banhammer.models.weighting import weighted_mean


class MultiTaskLoss(nn.Module):
    """The weighted sum of the violation, severity and verdict losses of a batch.

    The terms are the binary cross-entropy on the violation of each item, the cumulative-link
    loss on the severity of each item and the cross-entropy on the verdict of each message, each
    with its lambda of `LossWeights`. Each term is the mean weighted by the weight of the message
    (`BatchTargets`), so within a batch a message of weight 2 costs what the same message twice
    costs.

    The normaliser `sum(w)` is that of the batch, so the loss is a self-normalised importance
    estimator (a ratio estimator), as intended: it is slightly biased and consistent, and a batch
    of thinned negatives does not weigh more than a batch of positives for having a large total
    weight. Dividing by a fixed total (the weights of the whole epoch) would give an unbiased but
    noisier gradient, and the batches are length-grouped, so their totals differ.

    It owns the cutpoints (`severity`), which are learned parameters, so the optimizer must see
    them: keep it inside the model. Temperature scaling (D9) is not part of it.
    """

    def __init__(self, weights: LossWeights) -> None:
        """Take the lambdas; the cutpoints start at their defaults."""
        super().__init__()
        self._weights = weights
        self.severity = CumulativeLinkLoss()

    def forward(
        self,
        severity_scores: Tensor,
        verdict_logits: Tensor,
        targets: BatchTargets | None,
        violation_logits: Tensor | None = None,
    ) -> LossBreakdown:
        """The loss of a batch; without `violation_logits` (the flat baseline) that term is 0.

        Raises:
            InvalidBatchError: The batch has no labels.
        """
        if targets is None:
            message = "the loss needs a batch with labels"
            raise InvalidBatchError(message)
        verdict = weighted_mean(
            F.cross_entropy(verdict_logits.float(), targets.verdicts, reduction="none"),
            targets.message_weights,
        )
        severity = self.severity(severity_scores, targets.severities, targets.row_weights)
        violation = (
            weighted_mean(
                F.binary_cross_entropy_with_logits(
                    violation_logits.float(), targets.violations, reduction="none"
                ),
                targets.row_weights,
            )
            if violation_logits is not None
            else torch.zeros_like(severity)
        )
        total = (
            self._weights.violation * violation
            + self._weights.severity * severity
            + self._weights.verdict * verdict
        )
        return LossBreakdown(total=total, violation=violation, severity=severity, verdict=verdict)
