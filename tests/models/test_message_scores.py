import pytest
import torch
import torch.nn.functional as F

from banhammer.models.baseline import FlatBaseline
from banhammer.models.batching import ModelBatch, PaddingCollator
from banhammer.models.classifier import RuleConditionedClassifier
from banhammer.models.input_builder import InputBuilder
from banhammer.models.joint_decoder import JointDecoder
from banhammer.models.records import MessageText, RuleItem
from models_tiny import (
    HIDDEN_SIZE,
    PAD_ID,
    models_settings,
    sentence,
    tiny_encoder,
    tiny_tokenizer,
)

CPU = torch.device("cpu")


def builder() -> InputBuilder:
    return InputBuilder(tiny_tokenizer(), models_settings().layout)


def build_classifier() -> RuleConditionedClassifier:
    torch.manual_seed(0)
    return RuleConditionedClassifier(
        tiny_encoder(), HIDDEN_SIZE, models_settings(), CPU, torch.float32
    ).eval()


def make_batch() -> ModelBatch:
    first = builder().encode(
        MessageText(text=sentence(1, 2, 3), parent=sentence(4, 5)),
        [RuleItem(text=sentence(6, 7)), RuleItem(text=sentence(8)), RuleItem(text=sentence(9))],
    )
    second = builder().encode(MessageText(text=sentence(12)), [RuleItem(text=sentence(13, 14))])
    return PaddingCollator(PAD_ID).collate([first, second])


def flat_batch(*, labelled: bool = False) -> ModelBatch:
    assert not labelled
    messages = [
        builder().encode_flat(MessageText(text=sentence(*words)), None)
        for words in ((1, 2, 3), (4,), (5, 6))
    ]
    return PaddingCollator(PAD_ID).collate(messages)


def test_the_scores_of_a_classifier_are_the_inputs_of_its_decode() -> None:
    classifier = build_classifier()
    batch = make_batch()
    scores = classifier.scores(batch)
    prediction = classifier.predict(batch)
    decision = JointDecoder().decode(
        F.log_softmax(scores.verdict_logits, dim=-1), scores.severity_log_probabilities
    )
    assert scores.verdict_logits.shape == (2, 4)
    assert scores.severity_log_probabilities.shape == (2, 4)
    assert scores.verdict_logits.dtype == torch.float32
    assert decision.verdicts.tolist() == prediction.verdicts.tolist()
    assert decision.severities.tolist() == prediction.severities.tolist()
    assert scores.citation_rows is not None
    assert scores.citation_rows.tolist() == prediction.citation_rows.tolist()


def test_scoring_runs_under_inference_mode() -> None:
    scores = build_classifier().scores(make_batch())
    assert scores.verdict_logits.is_inference()
    assert scores.severity_log_probabilities.is_inference()


def test_the_severity_scores_are_those_of_the_cited_item() -> None:
    classifier = build_classifier()
    batch = make_batch()
    scores = classifier.scores(batch)
    assert scores.citation_rows is not None
    with torch.no_grad():
        output = classifier(batch)
        expected = classifier.objective.severity.log_probabilities(
            output.severity_scores[scores.citation_rows.clone()]
        )
    assert torch.allclose(scores.severity_log_probabilities, expected, atol=1e-6)


def test_the_flat_baseline_scores_cite_nothing() -> None:
    torch.manual_seed(0)
    baseline = FlatBaseline(
        tiny_encoder(), HIDDEN_SIZE, models_settings(), CPU, torch.float32
    ).eval()
    scores = baseline.scores(flat_batch(labelled=False))
    prediction = baseline.predict(flat_batch(labelled=False))
    assert scores.citation_rows is None
    decision = JointDecoder().decode(
        F.log_softmax(scores.verdict_logits, dim=-1), scores.severity_log_probabilities
    )
    assert decision.verdicts.tolist() == prediction.verdicts.tolist()


def test_the_decoded_verdict_distribution_puts_the_decoded_verdict_first() -> None:
    verdict = torch.log(torch.tensor([[0.40, 0.35, 0.20, 0.05], [0.7, 0.1, 0.1, 0.1]]))
    severity = torch.log(torch.tensor([[0.05, 0.30, 0.25, 0.40], [0.9, 0.05, 0.03, 0.02]]))
    decision = JointDecoder().decode(verdict, severity)
    assert torch.allclose(decision.verdict_probabilities.sum(dim=1), torch.ones(2))
    assert decision.verdict_probabilities.argmax(dim=1).tolist() == decision.verdicts.tolist()


def test_the_decoded_verdict_distribution_follows_the_best_valid_pair_of_each_verdict() -> None:
    verdict = torch.log(torch.tensor([[0.5, 0.3, 0.2, 0.0001]]))
    severity = torch.log(torch.tensor([[0.1, 0.4, 0.2, 0.3]]))
    best = torch.tensor([0.5 * 0.1, 0.3 * 0.4, 0.2 * 0.4, 0.0001 * 0.4])
    decision = JointDecoder().decode(verdict, severity)
    assert torch.allclose(decision.verdict_probabilities[0], best / best.sum(), atol=1e-5)


@pytest.mark.parametrize("rows", [1, 5])
def test_the_distribution_has_one_row_per_decoded_row(rows: int) -> None:
    decision = JointDecoder().decode(
        torch.log_softmax(torch.randn(rows, 4), dim=-1),
        torch.log_softmax(torch.randn(rows, 4), dim=-1),
    )
    assert decision.verdict_probabilities.shape == (rows, 4)


@pytest.mark.parametrize("weights_dtype", [torch.float32, torch.bfloat16])
def test_the_scores_are_float32_under_autocast_whatever_the_weights(
    weights_dtype: torch.dtype,
) -> None:
    torch.manual_seed(0)
    classifier = RuleConditionedClassifier(
        tiny_encoder(), HIDDEN_SIZE, models_settings(), CPU, weights_dtype
    ).eval()
    baseline = FlatBaseline(
        tiny_encoder(), HIDDEN_SIZE, models_settings(), CPU, weights_dtype
    ).eval()
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        rule_scores = classifier.scores(make_batch())
        flat_scores = baseline.scores(flat_batch())
    for scores in (rule_scores, flat_scores):
        assert scores.verdict_logits.dtype == torch.float32
        assert scores.severity_log_probabilities.dtype == torch.float32
