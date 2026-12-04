"""The cumulative-link ordinal loss with learned, ordered cutpoints (D18, doc 6.2)."""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from banhammer.models.constants import CUTPOINT_COUNT, INITIAL_BIAS, INITIAL_GAP
from banhammer.models.errors import InvalidBatchError
from banhammer.models.weighting import weighted_mean

SMALLEST_GAP = torch.finfo(torch.float32).tiny


class CumulativeLinkLoss(nn.Module):
    """Severity 0 to 3 of one item as a cumulative-link model on a score f.

    The cutpoints are theta = cumsum([b, softplus(d1), softplus(d2)]), so they are ordered for
    every value of the parameters. P(s <= k) = sigmoid(theta_k - f); the class probabilities are
    the differences of consecutive terms. The module has the parameters b and d1, d2 and is both
    the loss, `-log P(s = y)` averaged over items, and the source of the class probabilities the
    joint decode reads. It always computes in float32, whatever the dtype of the scores.
    """

    def __init__(self) -> None:
        """Start with cutpoints at -1, 0 and 1."""
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(INITIAL_BIAS))
        self.raw_gaps = nn.Parameter(
            torch.full((CUTPOINT_COUNT - 1,), math.log(math.expm1(INITIAL_GAP)))
        )

    def cutpoints(self) -> Tensor:
        """The three ordered cutpoints, theta_0 < theta_1 < theta_2."""
        return torch.cumsum(torch.cat([self.bias.reshape(1), self._gaps()]), dim=0)

    def log_probabilities(self, scores: Tensor) -> Tensor:
        """`log P(s = k)` for k = 0..3, one row per score, as a float32 tensor of shape `(n, 4)`.

        Each middle class uses sigmoid(a) - sigmoid(b) = sigmoid(a) sigmoid(-b) (1 - exp(b - a)),
        whose last factor is the cutpoint gap, so no probability is rounded to zero before the
        logarithm.
        """
        scores = scores.float()
        theta = self.cutpoints()
        first = F.logsigmoid(theta[0] - scores)
        last = F.logsigmoid(scores - theta[-1])
        middle = [
            F.logsigmoid(theta[k] - scores)
            + F.logsigmoid(scores - theta[k - 1])
            + torch.log(-torch.expm1(-gap))
            for k, gap in enumerate(self._gaps(), start=1)
        ]
        return torch.stack([first, *middle, last], dim=-1)

    def probabilities(self, scores: Tensor) -> Tensor:
        """`P(s = k)` for k = 0..3, one row per score; each row sums to 1."""
        return self.log_probabilities(scores).exp()

    def forward(self, scores: Tensor, targets: Tensor, weights: Tensor | None = None) -> Tensor:
        """The mean of `-log P(s = y)` over the items, weighted by `weights` when given.

        The weighted mean is `sum(w * loss) / sum(w)`, so equal weights give the plain mean.

        Raises:
            InvalidBatchError: There are no items, or `scores` and `targets` differ in length.
        """
        if scores.numel() == 0:
            message = "cannot compute the severity loss of an empty batch"
            raise InvalidBatchError(message)
        if scores.shape != targets.shape:
            message = f"scores {tuple(scores.shape)} and targets {tuple(targets.shape)} differ"
            raise InvalidBatchError(message)
        log_probabilities = self.log_probabilities(scores)
        if weights is None:
            return F.nll_loss(log_probabilities, targets)
        return weighted_mean(F.nll_loss(log_probabilities, targets, reduction="none"), weights)

    def _gaps(self) -> Tensor:
        return F.softplus(self.raw_gaps).clamp_min(SMALLEST_GAP)
