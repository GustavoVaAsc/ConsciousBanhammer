"""What the models return: raw scores, the decoded prediction and the loss terms."""

from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True)
class ClassifierOutput:
    """The raw outputs of `RuleConditionedClassifier.forward` for one batch.

    `violation_logits` and `severity_scores` hold one value per row (a message-item input),
    `verdict_logits` one row of 4 per message. `item_rows[m, s]` is the row of slot `s` of
    message `m`, or -1 where the message has fewer items.
    """

    violation_logits: Tensor
    severity_scores: Tensor
    verdict_logits: Tensor
    item_rows: Tensor


@dataclass(frozen=True)
class BaselineOutput:
    """The raw outputs of `FlatBaseline.forward`: severity score and verdict logits per message."""

    severity_scores: Tensor
    verdict_logits: Tensor


@dataclass(frozen=True)
class Prediction:
    """The decoded prediction of a batch, one entry per message (D7).

    `citation_rows` is the row of the cited item (the top violation score), absent for the flat
    baseline, which cites nothing. `off_grid_share` is the share of raw predictions outside the
    valid verdict and severity grid.
    """

    verdicts: Tensor
    severities: Tensor
    citation_rows: Tensor | None
    off_grid_share: float


@dataclass(frozen=True)
class LossBreakdown:
    """The weighted total of the loss and its three unweighted terms."""

    total: Tensor
    violation: Tensor
    severity: Tensor
    verdict: Tensor
