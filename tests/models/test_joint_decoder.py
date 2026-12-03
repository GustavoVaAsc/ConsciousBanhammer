import itertools

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from banhammer.core.constants import VALID_SEVERITIES, Verdict
from banhammer.models.errors import InvalidBatchError
from banhammer.models.joint_decoder import JointDecoder

VERDICTS = list(Verdict)
log_probability_rows = st.lists(
    st.floats(min_value=-20, max_value=0, allow_nan=False), min_size=4, max_size=4
)


def one_hot_log_probabilities(index: int) -> torch.Tensor:
    row = torch.full((4,), -10.0)
    row[index] = -0.01
    return row


def test_the_grid_mask_is_the_core_grid() -> None:
    mask = JointDecoder().grid_mask()
    for verdict, severity in itertools.product(VERDICTS, range(4)):
        assert bool(mask[verdict.ordinal, severity]) == verdict.admits(severity)


def test_a_valid_raw_prediction_is_kept() -> None:
    decision = JointDecoder().decode(
        one_hot_log_probabilities(Verdict.V2.ordinal).unsqueeze(0),
        one_hot_log_probabilities(3).unsqueeze(0),
    )
    assert decision.verdicts.tolist() == [Verdict.V2.ordinal]
    assert decision.severities.tolist() == [3]
    assert decision.off_grid_share == 0.0


def test_v0_with_severity_three_is_pulled_to_the_best_pair_on_the_grid() -> None:
    verdict = torch.log(torch.tensor([[0.4, 0.3, 0.2, 0.1]]))
    severity = torch.log(torch.tensor([[0.02, 0.04, 0.04, 0.9]]))
    decision = JointDecoder().decode(verdict, severity)
    assert decision.verdicts.tolist() == [Verdict.V2.ordinal]
    assert decision.severities.tolist() == [3]
    assert decision.off_grid_share == 1.0


def test_a_violation_verdict_with_severity_zero_is_pulled_onto_the_grid() -> None:
    verdict = one_hot_log_probabilities(Verdict.V3.ordinal).unsqueeze(0)
    severity = one_hot_log_probabilities(0).unsqueeze(0)
    decision = JointDecoder().decode(verdict, severity)
    assert VERDICTS[decision.verdicts.item()].admits(decision.severities.item())
    assert decision.off_grid_share == 1.0


def test_the_off_grid_share_counts_raw_predictions_outside_the_grid() -> None:
    verdict = torch.stack(
        [
            one_hot_log_probabilities(Verdict.V0.ordinal),
            one_hot_log_probabilities(Verdict.V0.ordinal),
            one_hot_log_probabilities(Verdict.V1.ordinal),
            one_hot_log_probabilities(Verdict.V3.ordinal),
        ]
    )
    severity = torch.stack(
        [
            one_hot_log_probabilities(0),
            one_hot_log_probabilities(2),
            one_hot_log_probabilities(3),
            one_hot_log_probabilities(1),
        ]
    )
    decision = JointDecoder().decode(verdict, severity)
    assert decision.off_grid_share == pytest.approx(0.5)


def test_a_batch_of_no_rows_is_rejected() -> None:
    empty = torch.empty(0, 4)
    with pytest.raises(InvalidBatchError, match="empty"):
        JointDecoder().decode(empty, empty)


def test_rows_of_the_wrong_width_are_rejected() -> None:
    with pytest.raises(InvalidBatchError, match="width"):
        JointDecoder().decode(torch.zeros(2, 3), torch.zeros(2, 4))


@settings(max_examples=100, deadline=None)
@given(
    verdict_rows=st.lists(log_probability_rows, min_size=1, max_size=12),
    severity_rows=st.lists(log_probability_rows, min_size=12, max_size=12),
)
def test_property_the_decoded_pair_is_always_on_the_grid_and_is_the_best_valid_pair(
    verdict_rows: list[list[float]], severity_rows: list[list[float]]
) -> None:
    verdict = torch.tensor(verdict_rows)
    severity = torch.tensor(severity_rows[: len(verdict_rows)])
    decision = JointDecoder().decode(verdict, severity)
    for row, (v_hat, s_hat) in enumerate(zip(decision.verdicts, decision.severities, strict=True)):
        assert VERDICTS[int(v_hat)].admits(int(s_hat))
        best = max(
            verdict[row, v.ordinal] + severity[row, s]
            for v in VERDICTS
            for s in sorted(VALID_SEVERITIES[v])
        )
        assert verdict[row, v_hat] + severity[row, s_hat] == pytest.approx(best.item())
    assert 0.0 <= decision.off_grid_share <= 1.0
