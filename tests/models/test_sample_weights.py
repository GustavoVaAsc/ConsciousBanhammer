import pytest
import torch
import torch.nn.functional as F
from pydantic import ValidationError

from banhammer.core.constants import Verdict
from banhammer.models.batching import BatchTargets, PaddingCollator
from banhammer.models.multi_task_loss import MultiTaskLoss
from banhammer.models.ordinal import CumulativeLinkLoss
from banhammer.models.records import EncodedMessage, MessageLabels
from banhammer.models.settings import LossWeights

PAD = 1


def labelled(*lengths: int, weight: float | None = None) -> EncodedMessage:
    item_ids = tuple(tuple(range(10, 10 + length)) for length in lengths)
    violations = tuple(index == 0 for index in range(len(lengths)))
    severities = tuple(2 if index == 0 else 0 for index in range(len(lengths)))
    labels = (
        MessageLabels(violations=violations, severities=severities, verdict=Verdict.V2)
        if weight is None
        else MessageLabels(
            violations=violations, severities=severities, verdict=Verdict.V2, weight=weight
        )
    )
    return EncodedMessage(item_ids=item_ids, labels=labels)


def test_a_label_weighs_one_unless_told_otherwise() -> None:
    labels = labelled(2).labels
    assert labels is not None
    assert labels.weight == 1.0


@pytest.mark.parametrize("weight", [0.0, -1.0])
def test_a_weight_must_be_positive(weight: float) -> None:
    with pytest.raises(ValidationError):
        labelled(2, weight=weight)


def test_the_flat_view_of_a_label_keeps_its_weight() -> None:
    labels = labelled(2, 3, weight=4.0).labels
    assert labels is not None
    assert labels.for_flat_baseline().weight == 4.0


def test_the_collator_gives_every_row_the_weight_of_its_message() -> None:
    batch = PaddingCollator(PAD).collate([labelled(3, 4, weight=2.0), labelled(2, weight=0.5)])
    assert batch.targets is not None
    assert batch.targets.message_weights.tolist() == [2.0, 0.5]
    assert batch.targets.row_weights.tolist() == [2.0, 2.0, 0.5]


def test_the_severity_loss_is_the_weighted_mean_of_the_item_losses() -> None:
    loss = CumulativeLinkLoss()
    scores = torch.tensor([0.5, -1.0, 2.0])
    targets = torch.tensor([1, 0, 3])
    weights = torch.tensor([3.0, 1.0, 2.0])
    each = -loss.log_probabilities(scores).gather(1, targets.unsqueeze(1)).squeeze(1)
    expected = (weights * each).sum() / weights.sum()
    assert torch.allclose(loss(scores, targets, weights), expected)


def test_equal_weights_give_the_unweighted_mean() -> None:
    loss = CumulativeLinkLoss()
    scores = torch.tensor([0.5, -1.0, 2.0])
    targets = torch.tensor([1, 0, 3])
    assert torch.allclose(loss(scores, targets, torch.full((3,), 7.0)), loss(scores, targets))


def two_messages(message_weights: tuple[float, float]) -> BatchTargets:
    first, second = message_weights
    return BatchTargets(
        violations=torch.tensor([1.0, 0.0, 1.0]),
        severities=torch.tensor([2, 0, 1]),
        verdicts=torch.tensor([2, 1]),
        message_weights=torch.tensor(message_weights),
        row_weights=torch.tensor([first, first, second]),
    )


def test_the_verdict_term_is_the_weighted_mean_of_the_cross_entropies() -> None:
    objective = MultiTaskLoss(LossWeights(violation=0.0, severity=0.0, verdict=1.0))
    logits = torch.tensor([[0.1, 0.2, 2.0, 0.0], [1.0, 0.5, 0.0, -1.0]])
    breakdown = objective(torch.zeros(3), logits, two_messages((3.0, 1.0)), torch.zeros(3))
    each = F.cross_entropy(logits, torch.tensor([2, 1]), reduction="none")
    assert torch.allclose(breakdown.verdict, (3.0 * each[0] + each[1]) / 4.0)


def test_a_message_weighted_two_costs_what_the_message_twice_costs() -> None:
    objective = MultiTaskLoss(LossWeights(violation=1.0, severity=1.0, verdict=1.0))
    logits = torch.tensor([[0.1, 0.2, 2.0, 0.0], [1.0, 0.5, 0.0, -1.0]])
    weighted = objective(
        torch.tensor([0.3, -0.2, 0.9]),
        logits,
        two_messages((2.0, 1.0)),
        torch.tensor([0.4, -0.1, 1.2]),
    ).total
    twice = BatchTargets(
        violations=torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0]),
        severities=torch.tensor([2, 0, 2, 0, 1]),
        verdicts=torch.tensor([2, 2, 1]),
        message_weights=torch.ones(3),
        row_weights=torch.ones(5),
    )
    repeated = objective(
        torch.tensor([0.3, -0.2, 0.3, -0.2, 0.9]),
        logits[[0, 0, 1]],
        twice,
        torch.tensor([0.4, -0.1, 0.4, -0.1, 1.2]),
    ).total
    assert torch.allclose(weighted, repeated)
