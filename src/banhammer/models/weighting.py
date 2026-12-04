"""The weighted mean of per-item losses.

Functional module: a stateless tensor formula shared by the severity and the multi-task loss.
"""

from torch import Tensor


def weighted_mean(values: Tensor, weights: Tensor) -> Tensor:
    """`sum(w * v) / sum(w)`: equal weights give the plain mean, and a weight of 2 counts twice."""
    return (values * weights).sum() / weights.sum()
