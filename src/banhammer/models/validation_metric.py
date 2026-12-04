"""The validation score of a training run: the quadratic weighted kappa of the verdicts (D26, D30).

Functional module: a stateless metric formula over tensors.

`evaluation.metrics.weighted_kappa` is the same formula on NumPy confusion matrices. The layers
contract keeps `models` from importing `evaluation`, so the formula is written here once more
for the early stopping, and a test pins it to scikit-learn.
"""

import math

import torch
from torch import Tensor

from banhammer.models.constants import VERDICT_COUNT


def verdict_quadratic_kappa(true: Tensor, pred: Tensor) -> float:
    """Cohen's kappa with quadratic weights between two tensors of verdict ordinals.

    `nan` when there are no rows or the margins leave no expected disagreement (gold and
    prediction all in the same one class), where the kappa is undefined.
    """
    if true.numel() == 0:
        return math.nan
    confusion = torch.bincount(true * VERDICT_COUNT + pred, minlength=VERDICT_COUNT**2)
    confusion = confusion.reshape(VERDICT_COUNT, VERDICT_COUNT).double()
    classes = torch.arange(VERDICT_COUNT, dtype=torch.double)
    weights = (classes.unsqueeze(1) - classes.unsqueeze(0)).square() / (VERDICT_COUNT - 1) ** 2
    expected = torch.outer(confusion.sum(dim=1), confusion.sum(dim=0)) / confusion.sum()
    expected_disagreement = (weights * expected).sum().item()
    if expected_disagreement == 0:
        return math.nan
    return 1.0 - (weights * confusion).sum().item() / expected_disagreement
