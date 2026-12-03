import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from banhammer.models.errors import InvalidBatchError
from banhammer.models.ordinal import CumulativeLinkLoss

SEVERITY_CLASSES = 4

finite_scores = st.lists(
    st.floats(min_value=-30, max_value=30, allow_nan=False), min_size=1, max_size=16
)
cutpoint_parameters = st.tuples(
    st.floats(min_value=-5, max_value=5, allow_nan=False),
    st.floats(min_value=-8, max_value=8, allow_nan=False),
    st.floats(min_value=-8, max_value=8, allow_nan=False),
)


def make_loss(bias: float, first_gap: float, second_gap: float) -> CumulativeLinkLoss:
    loss = CumulativeLinkLoss()
    with torch.no_grad():
        loss.bias.fill_(bias)
        loss.raw_gaps.copy_(torch.tensor([first_gap, second_gap]))
    return loss


def test_the_cutpoints_follow_the_cumulative_softplus_formula() -> None:
    loss = make_loss(0.5, 0.0, 1.0)
    expected = torch.tensor(
        [0.5, 0.5 + torch.nn.functional.softplus(torch.tensor(0.0)).item(), 0.0]
    )
    expected[2] = expected[1] + torch.nn.functional.softplus(torch.tensor(1.0)).item()
    assert torch.allclose(loss.cutpoints(), expected)


def test_a_fresh_loss_has_ordered_cutpoints() -> None:
    cutpoints = CumulativeLinkLoss().cutpoints()
    assert cutpoints.shape == (3,)
    assert bool((cutpoints[1:] > cutpoints[:-1]).all())


def test_the_probabilities_match_the_doc_formula_on_a_hand_case() -> None:
    loss = make_loss(0.0, 0.0, 0.0)
    theta = loss.cutpoints()
    score = torch.tensor([0.3])
    cumulative = torch.sigmoid(theta - score)
    expected = torch.stack(
        [
            cumulative[0],
            cumulative[1] - cumulative[0],
            cumulative[2] - cumulative[1],
            1 - cumulative[2],
        ]
    )
    assert torch.allclose(loss.probabilities(score)[0], expected, atol=1e-6)


def test_the_loss_is_the_mean_negative_log_probability_of_the_target() -> None:
    loss = CumulativeLinkLoss()
    scores = torch.tensor([-1.0, 0.2, 2.5])
    targets = torch.tensor([0, 2, 3])
    probabilities = loss.probabilities(scores)
    expected = -probabilities[torch.arange(3), targets].log().mean()
    assert torch.allclose(loss(scores, targets), expected, atol=1e-6)


def test_a_higher_score_moves_mass_to_higher_severities() -> None:
    loss = CumulativeLinkLoss()
    low = loss.probabilities(torch.tensor([-6.0]))[0]
    high = loss.probabilities(torch.tensor([6.0]))[0]
    assert low.argmax().item() == 0
    assert high.argmax().item() == SEVERITY_CLASSES - 1


def test_gradients_reach_the_scores_the_bias_and_the_gaps() -> None:
    loss = CumulativeLinkLoss()
    scores = torch.tensor([-1.0, 0.0, 1.0, 2.0], requires_grad=True)
    loss(scores, torch.tensor([0, 1, 2, 3])).backward()
    assert scores.grad is not None
    assert bool((scores.grad != 0).all())
    assert loss.bias.grad is not None
    assert loss.raw_gaps.grad is not None
    assert bool((loss.raw_gaps.grad != 0).all())


def test_training_steps_keep_the_cutpoints_ordered() -> None:
    torch.manual_seed(0)
    loss = CumulativeLinkLoss()
    optimizer = torch.optim.SGD(loss.parameters(), lr=5.0)
    scores = torch.randn(32)
    targets = torch.randint(0, SEVERITY_CLASSES, (32,))
    for _ in range(25):
        optimizer.zero_grad()
        loss(scores, targets).backward()
        optimizer.step()
        cutpoints = loss.cutpoints()
        assert bool((cutpoints[1:] > cutpoints[:-1]).all())


def test_the_loss_stays_finite_for_extreme_scores() -> None:
    loss = CumulativeLinkLoss()
    scores = torch.tensor([-1e4, 1e4, -1e4, 1e4], requires_grad=True)
    value = loss(scores, torch.tensor([3, 0, 0, 3]))
    value.backward()
    assert torch.isfinite(value)
    assert scores.grad is not None
    assert bool(torch.isfinite(scores.grad).all())


def test_bfloat16_scores_are_scored_in_float32() -> None:
    log_probabilities = CumulativeLinkLoss().log_probabilities(torch.zeros(2, dtype=torch.bfloat16))
    assert log_probabilities.dtype == torch.float32


def test_an_empty_batch_has_no_loss() -> None:
    with pytest.raises(InvalidBatchError, match="empty"):
        CumulativeLinkLoss()(torch.empty(0), torch.empty(0, dtype=torch.long))


@settings(max_examples=60, deadline=None)
@given(scores=finite_scores, parameters=cutpoint_parameters)
def test_property_probabilities_sum_to_one_and_cutpoints_are_ordered(
    scores: list[float], parameters: tuple[float, float, float]
) -> None:
    loss = make_loss(*parameters)
    cutpoints = loss.cutpoints()
    assert bool((cutpoints[1:] > cutpoints[:-1]).all())
    probabilities = loss.probabilities(torch.tensor(scores))
    assert probabilities.shape == (len(scores), SEVERITY_CLASSES)
    assert bool((probabilities >= 0).all())
    assert torch.allclose(probabilities.sum(dim=1), torch.ones(len(scores)), atol=1e-5)
