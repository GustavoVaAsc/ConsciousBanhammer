"""The joint decode of verdict and severity over the valid grid (D7, doc 6.2)."""

from dataclasses import dataclass

import torch
from torch import Tensor

from banhammer.core.constants import VALID_SEVERITIES, Verdict
from banhammer.models.constants import ROW_TENSOR_DIMENSIONS, SEVERITY_COUNT, VERDICT_COUNT
from banhammer.models.errors import InvalidBatchError


@dataclass(frozen=True)
class JointDecision:
    """The decoded verdicts and severities of a batch, and how often the raw argmax left the grid.

    `verdicts` holds `Verdict` ordinals and `severities` holds severities, both as long tensors.
    `off_grid_share` is the share of rows whose independent argmaxes (verdict, severity) are not a
    valid pair, the diagnostic of doc 6.2.
    """

    verdicts: Tensor
    severities: Tensor
    off_grid_share: float


class JointDecoder:
    """Picks, per row, the valid (verdict, severity) pair that maximises `log P(v) + log P(s)`.

    The valid pairs are the grid of D7, read from `banhammer.core.constants`.
    """

    def __init__(self) -> None:
        """Build the grid mask from the core grid."""
        self._grid = torch.zeros(VERDICT_COUNT, SEVERITY_COUNT, dtype=torch.bool)
        for verdict in Verdict:
            for severity in VALID_SEVERITIES[verdict]:
                self._grid[verdict.ordinal, severity] = True

    def grid_mask(self) -> Tensor:
        """A boolean tensor of shape `(verdicts, severities)`, true on the valid pairs."""
        return self._grid.clone()

    def decode(
        self, verdict_log_probabilities: Tensor, severity_log_probabilities: Tensor
    ) -> JointDecision:
        """Decode rows of verdict and severity log-probabilities, each of shape `(n, width)`.

        Raises:
            InvalidBatchError: There are no rows, or a width is not 4 verdicts or 4 severities.
        """
        self._check(verdict_log_probabilities, severity_log_probabilities)
        grid = self._grid.to(verdict_log_probabilities.device)
        pairs = verdict_log_probabilities.unsqueeze(2) + severity_log_probabilities.unsqueeze(1)
        best = pairs.masked_fill(~grid, float("-inf")).flatten(start_dim=1).argmax(dim=1)
        raw_verdicts = verdict_log_probabilities.argmax(dim=1)
        raw_severities = severity_log_probabilities.argmax(dim=1)
        off_grid = ~grid[raw_verdicts, raw_severities]
        return JointDecision(
            verdicts=best // SEVERITY_COUNT,
            severities=best % SEVERITY_COUNT,
            off_grid_share=off_grid.float().mean().item(),
        )

    @staticmethod
    def _check(verdicts: Tensor, severities: Tensor) -> None:
        shapes = (tuple(verdicts.shape), tuple(severities.shape))
        if (
            any(len(shape) != ROW_TENSOR_DIMENSIONS for shape in shapes)
            or shapes[0][0] != shapes[1][0]
        ):
            message = f"expected two (n, width) tensors of the same length, got {shapes}"
            raise InvalidBatchError(message)
        if verdicts.shape[0] == 0:
            message = "cannot decode an empty batch"
            raise InvalidBatchError(message)
        if verdicts.shape[1] != VERDICT_COUNT or severities.shape[1] != SEVERITY_COUNT:
            message = (
                f"width must be {VERDICT_COUNT} verdicts and {SEVERITY_COUNT} severities, "
                f"got {verdicts.shape[1]} and {severities.shape[1]}"
            )
            raise InvalidBatchError(message)
