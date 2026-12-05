import logging

import pytest
import torch
import torch.nn.functional as F

from banhammer.models.baseline import FlatBaseline
from banhammer.models.batching import LengthGroupedBatcher, PaddingCollator
from banhammer.models.classifier import RuleConditionedClassifier
from banhammer.models.errors import CalibrationError
from banhammer.models.joint_decoder import JointDecoder
from banhammer.models.scoring import ScoreCollector
from banhammer.models.settings import BatchingSettings, CalibrationSettings
from banhammer.models.temperature import TemperatureScaler
from models_tiny import HIDDEN_SIZE, PAD_ID, models_settings, tiny_encoder
from models_training import encoded_messages

CPU = torch.device("cpu")


def collector(max_rows: int = 4) -> ScoreCollector:
    return ScoreCollector(
        LengthGroupedBatcher(BatchingSettings(max_rows=max_rows, chunk_factor=2)),
        PaddingCollator(PAD_ID),
        CPU,
        torch.bfloat16,
    )


def classifier() -> RuleConditionedClassifier:
    torch.manual_seed(0)
    return RuleConditionedClassifier(
        tiny_encoder(), HIDDEN_SIZE, models_settings(), CPU, torch.float32
    )


def test_the_scores_come_back_in_the_order_of_the_messages_whatever_the_batches() -> None:
    model = classifier()
    messages = encoded_messages()
    together = collector(max_rows=4).collect(model, messages)
    for position, message in enumerate(messages):
        alone = collector(max_rows=100).collect(model, [message])
        assert torch.allclose(together.verdict_logits[position], alone.verdict_logits[0], atol=1e-2)
        assert together.citation_slots is not None
        assert alone.citation_slots is not None
        assert together.citation_slots[position] == alone.citation_slots[0]


def test_the_citation_slot_is_the_position_of_a_rule_in_its_ruleset() -> None:
    scores = collector().collect(classifier(), encoded_messages())
    assert scores.citation_slots is not None
    assert scores.citation_slots.min() >= 0
    assert scores.citation_slots.max() < 3


def test_the_scores_are_float32_and_ordinary_tensors_that_autograd_can_use() -> None:
    scores = collector().collect(classifier(), encoded_messages())
    assert scores.verdict_logits.dtype == torch.float32
    assert scores.severity_log_probabilities.shape == (4, 4)
    assert not scores.verdict_logits.is_inference()
    leaf = scores.verdict_logits.clone().requires_grad_()
    F.cross_entropy(leaf, torch.zeros(4, dtype=torch.long)).backward()


def test_the_mode_of_the_model_is_restored() -> None:
    model = classifier().train()
    collector().collect(model, encoded_messages())
    assert model.training
    collector().collect(model.eval(), encoded_messages())
    assert not model.training


def test_the_flat_baseline_has_no_citations() -> None:
    torch.manual_seed(0)
    baseline = FlatBaseline(tiny_encoder(), HIDDEN_SIZE, models_settings(), CPU, torch.float32)
    scores = collector().collect(baseline, encoded_messages(flat=True))
    assert scores.citation_slots is None
    assert scores.verdict_logits.shape == (4, 4)


def test_no_messages_have_no_scores() -> None:
    scores = collector().collect(classifier(), [])
    assert scores.verdict_logits.shape == (0, 4)


def scaler(minimum: float = 0.05, maximum: float = 20.0) -> TemperatureScaler:
    return TemperatureScaler(
        CalibrationSettings(max_iterations=50, min_temperature=minimum, max_temperature=maximum)
    )


def sampled_labels(logits: torch.Tensor, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.multinomial(F.softmax(logits, dim=1), 1, generator=generator).squeeze(1)


def test_an_overconfident_model_gets_a_temperature_above_one() -> None:
    generator = torch.Generator().manual_seed(1)
    honest = torch.randn(4000, 4, generator=generator)
    labels = sampled_labels(honest)
    calibration = scaler().fit(honest * 3.0, labels)
    assert calibration.temperature == pytest.approx(3.0, rel=0.1)
    assert calibration.nll_after < calibration.nll_before
    assert calibration.n_examples == 4000


def test_a_calibrated_model_keeps_a_temperature_near_one() -> None:
    generator = torch.Generator().manual_seed(2)
    honest = torch.randn(4000, 4, generator=generator)
    calibration = scaler().fit(honest, sampled_labels(honest, seed=5))
    assert calibration.temperature == pytest.approx(1.0, abs=0.1)


def test_a_perfectly_separated_set_gets_a_finite_temperature_inside_the_range() -> None:
    logits = torch.tensor([[9.0, 0, 0, 0], [0, 9.0, 0, 0], [0, 0, 9.0, 0], [0, 0, 0, 9.0]])
    calibration = scaler(minimum=0.2).fit(logits, torch.arange(4))
    assert 0.2 <= calibration.temperature < 1.0
    assert calibration.nll_after <= calibration.nll_before


def test_a_model_that_is_confidently_wrong_is_held_at_the_upper_bound() -> None:
    logits = torch.tensor([[9.0, 0, 0, 0], [0, 9.0, 0, 0], [0, 0, 9.0, 0], [0, 0, 0, 9.0]])
    calibration = scaler(maximum=5.0).fit(logits, torch.tensor([1, 2, 3, 0]))
    assert calibration.temperature == pytest.approx(5.0, rel=1e-3)
    assert calibration.at_bound


def test_a_fit_that_ends_on_a_bound_logs_a_warning_with_counts_only(
    caplog: pytest.LogCaptureFixture,
) -> None:
    logits = torch.tensor([[9.0, 0, 0, 0], [0, 9.0, 0, 0], [0, 0, 9.0, 0], [0, 0, 0, 9.0]])
    with caplog.at_level(logging.WARNING, logger="banhammer.models.temperature"):
        scaler(maximum=5.0).fit(logits, torch.tensor([1, 2, 3, 0]))
    (record,) = caplog.records
    assert record.levelno == logging.WARNING
    assert "bound" in record.getMessage()
    assert "4 rows" in record.getMessage()


def test_a_fit_inside_the_range_is_not_at_a_bound_and_logs_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    generator = torch.Generator().manual_seed(2)
    honest = torch.randn(4000, 4, generator=generator)
    with caplog.at_level(logging.WARNING, logger="banhammer.models.temperature"):
        calibration = scaler().fit(honest, sampled_labels(honest, seed=5))
    assert not calibration.at_bound
    assert not caplog.records


def test_a_weight_of_two_counts_like_a_repeated_row() -> None:
    generator = torch.Generator().manual_seed(3)
    logits = torch.randn(60, 4, generator=generator) * 2
    labels = sampled_labels(logits, seed=4)
    weights = torch.ones(60)
    weights[:10] = 2.0
    weighted = scaler().fit(logits, labels, weights)
    repeated = scaler().fit(torch.cat([logits, logits[:10]]), torch.cat([labels, labels[:10]]))
    assert weighted.temperature == pytest.approx(repeated.temperature, rel=1e-3)


def test_logits_made_in_inference_mode_can_be_fitted_outside_it() -> None:
    with torch.inference_mode():
        logits = torch.randn(200, 4) * 2
    calibration = scaler().fit(logits, sampled_labels(logits.clone()))
    assert calibration.temperature > 0


def test_fitting_inside_inference_mode_is_refused() -> None:
    logits = torch.randn(20, 4)
    with torch.inference_mode(), pytest.raises(CalibrationError, match="inference"):
        scaler().fit(logits, torch.zeros(20, dtype=torch.long))


def test_the_inputs_are_left_alone() -> None:
    logits = torch.randn(50, 4)
    before = logits.clone()
    scaler().fit(logits, sampled_labels(logits))
    assert torch.equal(logits, before)
    assert not logits.requires_grad


def test_no_rows_cannot_be_fitted() -> None:
    with pytest.raises(CalibrationError, match="no rows"):
        scaler().fit(torch.empty(0, 4), torch.empty(0, dtype=torch.long))


def test_applying_a_temperature_divides_the_logits() -> None:
    logits = torch.tensor([[2.0, 4.0, 0.0, 6.0]])
    assert torch.equal(TemperatureScaler.apply(logits, 2.0), torch.tensor([[1.0, 2.0, 0.0, 3.0]]))


def flipping_data() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    rows = 600
    labels = torch.randint(0, 4, (rows,), generator=generator)
    logits = torch.randn(rows, 4, generator=generator) * 1.5
    logits[torch.arange(rows), labels] += 1.0
    severity = torch.full((rows, 4), -4.0)
    severity[torch.arange(rows), labels] = -0.1
    severity = F.log_softmax(severity + torch.randn(rows, 4, generator=generator), dim=1)
    return logits, severity, labels


def written_nll(
    logits: torch.Tensor, severity: torch.Tensor, labels: torch.Tensor, temperature: float
) -> float:
    decision = JointDecoder().decode(
        F.log_softmax(TemperatureScaler.apply(logits, temperature), dim=-1),
        TemperatureScaler.apply_severity(severity, temperature),
    )
    return F.nll_loss(decision.verdict_probabilities.log(), labels).item()


def test_the_fit_lowers_the_nll_of_the_written_joint_distribution_where_the_decode_flips() -> None:
    logits, severity, labels = flipping_data()
    flipped = JointDecoder().decode(F.log_softmax(logits, dim=-1), severity).verdicts
    assert (flipped != logits.argmax(dim=1)).any()
    calibration = scaler().fit(logits, labels, severity_log_probabilities=severity)
    assert calibration.nll_before == pytest.approx(written_nll(logits, severity, labels, 1.0))
    assert calibration.nll_after == pytest.approx(
        written_nll(logits, severity, labels, calibration.temperature)
    )
    assert calibration.nll_after < calibration.nll_before


def test_the_joint_fit_beats_the_temperature_of_the_verdict_head_alone() -> None:
    logits, severity, labels = flipping_data()
    joint = scaler().fit(logits, labels, severity_log_probabilities=severity)
    head_only = scaler().fit(logits, labels)
    assert joint.temperature != pytest.approx(head_only.temperature, rel=1e-2)
    assert written_nll(logits, severity, labels, joint.temperature) < written_nll(
        logits, severity, labels, head_only.temperature
    )


def test_the_offsets_are_the_best_valid_severity_log_probability_of_each_verdict() -> None:
    severity = torch.log(torch.tensor([[0.1, 0.2, 0.3, 0.4]]))
    offsets = JointDecoder().verdict_offsets(severity)
    expected = torch.log(torch.tensor([[0.1, 0.3, 0.4, 0.4]]))
    assert torch.allclose(offsets, expected)


@pytest.mark.parametrize("shape", [(2, 4), (3, 5), (3, 4, 1), (12,)])
def test_severity_log_probabilities_that_do_not_fit_the_logits_are_refused(
    shape: tuple[int, ...],
) -> None:
    with pytest.raises(CalibrationError, match="differ in shape"):
        scaler().fit(
            torch.zeros(3, 4),
            torch.zeros(3, dtype=torch.long),
            severity_log_probabilities=torch.zeros(shape),
        )


def test_applying_a_temperature_to_the_severity_renormalises_it() -> None:
    severity = torch.log(torch.tensor([[0.7, 0.1, 0.1, 0.1]]))
    scaled = TemperatureScaler.apply_severity(severity, 2.0)
    assert torch.allclose(scaled.exp().sum(dim=1), torch.ones(1))
    assert scaled.exp().max() < severity.exp().max()


def confident_wrong_severity_data() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(3)
    rows = 800
    labels = torch.randint(0, 4, (rows,), generator=generator)

    def guesses(accuracy: float) -> torch.Tensor:
        wrong = (labels + torch.randint(1, 4, (rows,), generator=generator)) % 4
        return torch.where(torch.rand(rows, generator=generator) < accuracy, labels, wrong)

    logits = torch.randn(rows, 4, generator=generator)
    logits[torch.arange(rows), guesses(0.85)] += 3.0
    severity = torch.full((rows, 4), -30.0)
    severity[torch.arange(rows), guesses(0.8)] = -0.001
    return logits, F.log_softmax(severity, dim=1), labels


def test_a_confident_wrong_severity_head_is_flattened_by_the_temperature() -> None:
    logits, severity, labels = confident_wrong_severity_data()
    calibration = scaler().fit(logits, labels, severity_log_probabilities=severity)
    assert not calibration.at_bound
    assert calibration.nll_after < 1.2
    assert calibration.nll_after < calibration.nll_before - 2.0
