import copy

import pytest
import torch
import torch.nn.functional as F

from banhammer.core.constants import Verdict
from banhammer.models.batching import ModelBatch, PaddingCollator
from banhammer.models.classifier import RuleConditionedClassifier
from banhammer.models.errors import InvalidBatchError
from banhammer.models.input_builder import InputBuilder
from banhammer.models.joint_decoder import JointDecoder
from banhammer.models.records import EncodedMessage, MessageLabels, MessageText, RuleItem
from models_tiny import (
    HIDDEN_SIZE,
    PAD_ID,
    models_settings,
    sentence,
    tiny_encoder,
    tiny_tokenizer,
)

CPU = torch.device("cpu")


def build_classifier(
    dtype: torch.dtype = torch.float32, **weights: float
) -> RuleConditionedClassifier:
    torch.manual_seed(0)
    return RuleConditionedClassifier(
        tiny_encoder(dtype), HIDDEN_SIZE, models_settings(**weights), CPU, dtype
    ).eval()


def labelled_messages() -> list[EncodedMessage]:
    builder = InputBuilder(tiny_tokenizer(), models_settings().layout)
    first = builder.encode(
        MessageText(text=sentence(1, 2, 3), parent=sentence(4, 5)),
        [
            RuleItem(text=sentence(6, 7)),
            RuleItem(text=sentence(8)),
            RuleItem(text=sentence(9, 10, 11)),
        ],
    )
    second = builder.encode(MessageText(text=sentence(12)), [RuleItem(text=sentence(13, 14))])
    first_labels = MessageLabels(
        violations=(False, True, False), severities=(0, 2, 0), verdict=Verdict.V1
    )
    second_labels = MessageLabels(violations=(False,), severities=(0,), verdict=Verdict.V0)
    return [
        first.model_copy(update={"labels": first_labels}),
        second.model_copy(update={"labels": second_labels}),
    ]


def make_batch() -> ModelBatch:
    return PaddingCollator(PAD_ID).collate(labelled_messages())


def test_forward_returns_a_score_per_item_and_a_verdict_per_message() -> None:
    output = build_classifier()(make_batch())
    assert output.violation_logits.shape == (4,)
    assert output.severity_scores.shape == (4,)
    assert output.verdict_logits.shape == (2, 4)
    assert output.item_rows.tolist() == [[0, 1, 2], [3, -1, -1]]


def test_the_verdict_head_reads_the_element_wise_max_over_the_items_of_each_message() -> None:
    classifier = build_classifier()
    batch = make_batch()
    seen: list[torch.Tensor] = []
    classifier.verdict_head.register_forward_hook(lambda _m, inputs, _o: seen.append(inputs[0]))
    pooled = classifier.encoder(batch.input_ids, batch.attention_mask)
    classifier(batch)
    expected = torch.stack([pooled[:3].amax(dim=0), pooled[3:].amax(dim=0)])
    assert torch.allclose(seen[0], expected, atol=1e-6)


def test_the_citation_is_the_item_with_the_highest_violation_score() -> None:
    classifier = build_classifier()
    batch = make_batch()
    output = classifier(batch)
    prediction = classifier.predict(batch)
    scores = output.violation_logits.detach()
    assert prediction.citation_rows.tolist() == [int(scores[:3].argmax()), 3]


def test_the_severity_is_decoded_from_the_cited_item_and_the_verdict_head() -> None:
    classifier = build_classifier()
    batch = make_batch()
    output = classifier(batch)
    prediction = classifier.predict(batch)
    cited = output.severity_scores[prediction.citation_rows.clone()]
    severity_log_probabilities = classifier.objective.severity.log_probabilities(cited)
    expected = JointDecoder().decode(
        F.log_softmax(output.verdict_logits.float(), dim=-1), severity_log_probabilities
    )
    assert prediction.verdicts.tolist() == expected.verdicts.tolist()
    assert prediction.severities.tolist() == expected.severities.tolist()
    assert prediction.off_grid_share == pytest.approx(expected.off_grid_share)


def test_every_prediction_is_on_the_valid_grid() -> None:
    prediction = build_classifier().predict(make_batch())
    for verdict, severity in zip(
        prediction.verdicts.tolist(), prediction.severities.tolist(), strict=True
    ):
        assert list(Verdict)[verdict].admits(severity)


def test_the_loss_is_the_weighted_sum_of_the_three_terms() -> None:
    classifier = build_classifier(violation=0.5, severity=2.0, verdict=3.0)
    batch = make_batch()
    output = classifier(batch)
    losses = classifier.loss(output, batch)
    targets = batch.targets
    assert targets is not None
    bce = F.binary_cross_entropy_with_logits(output.violation_logits.float(), targets.violations)
    clm = classifier.objective.severity(output.severity_scores, targets.severities)
    ce = F.cross_entropy(output.verdict_logits.float(), targets.verdicts)
    assert torch.allclose(losses.violation, bce)
    assert torch.allclose(losses.severity, clm)
    assert torch.allclose(losses.verdict, ce)
    assert torch.allclose(losses.total, 0.5 * bce + 2.0 * clm + 3.0 * ce)


def test_a_zero_weight_removes_its_term_from_the_gradient() -> None:
    classifier = build_classifier(violation=0.0, severity=0.0, verdict=1.0)
    batch = make_batch()
    classifier.loss(classifier(batch), batch).total.backward()
    assert (
        classifier.violation_head.weight.grad is None
        or not classifier.violation_head.weight.grad.any()
    )
    assert (
        classifier.objective.severity.bias.grad is None
        or not classifier.objective.severity.bias.grad.any()
    )
    assert classifier.verdict_head.weight.grad is not None
    assert classifier.verdict_head.weight.grad.any()


def test_gradients_reach_the_encoder_the_three_heads_and_the_cutpoints() -> None:
    classifier = build_classifier()
    batch = make_batch()
    classifier.loss(classifier(batch), batch).total.backward()
    for name, parameter in classifier.named_parameters():
        assert parameter.grad is not None, name
    assert classifier.encoder.encoder.embeddings.word_embeddings.weight.grad.abs().sum() > 0
    for head in (classifier.violation_head, classifier.severity_head, classifier.verdict_head):
        assert head.weight.grad.abs().sum() > 0
    assert classifier.objective.severity.raw_gaps.grad.abs().sum() > 0


def test_forward_changes_neither_the_parameters_nor_the_mode() -> None:
    classifier = build_classifier()
    before = copy.deepcopy(classifier.state_dict())
    batch = make_batch()
    first = classifier(batch)
    second = classifier(batch)
    assert not classifier.training
    assert all(
        torch.equal(before[name], tensor) for name, tensor in classifier.state_dict().items()
    )
    assert torch.equal(first.verdict_logits, second.verdict_logits)


def test_a_message_scores_the_same_alone_and_padded_in_a_batch() -> None:
    classifier = build_classifier()
    messages = labelled_messages()
    together = classifier(PaddingCollator(PAD_ID).collate(messages))
    alone = classifier(PaddingCollator(PAD_ID).collate(messages[1:]))
    assert torch.allclose(together.verdict_logits[1], alone.verdict_logits[0], atol=1e-5)
    assert torch.allclose(together.violation_logits[3], alone.violation_logits[0], atol=1e-5)


def test_predict_runs_under_inference_mode() -> None:
    prediction = build_classifier().predict(make_batch())
    assert prediction.verdicts.is_inference()
    assert not prediction.verdicts.requires_grad


def test_a_bfloat16_model_runs_and_its_loss_is_finite() -> None:
    classifier = build_classifier(torch.bfloat16)
    batch = make_batch()
    output = classifier(batch)
    assert output.verdict_logits.dtype == torch.bfloat16
    assert torch.isfinite(classifier.loss(output, batch).total)


def test_the_loss_needs_labels() -> None:
    classifier = build_classifier()
    unlabelled = PaddingCollator(PAD_ID).collate(
        [message.model_copy(update={"labels": None}) for message in labelled_messages()]
    )
    with pytest.raises(InvalidBatchError, match="labels"):
        classifier.loss(classifier(unlabelled), unlabelled)
