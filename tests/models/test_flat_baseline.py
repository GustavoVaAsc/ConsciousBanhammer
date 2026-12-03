import pytest
import torch
import torch.nn.functional as F

from banhammer.core.constants import Verdict
from banhammer.models.baseline import FlatBaseline
from banhammer.models.batching import ModelBatch, PaddingCollator
from banhammer.models.errors import InvalidBatchError
from banhammer.models.input_builder import InputBuilder
from banhammer.models.records import EncodedMessage, MessageLabels, MessageText
from models_tiny import (
    HIDDEN_SIZE,
    PAD_ID,
    models_settings,
    sentence,
    tiny_encoder,
    tiny_tokenizer,
)

CPU = torch.device("cpu")


def build_baseline(**weights: float) -> FlatBaseline:
    torch.manual_seed(0)
    return FlatBaseline(
        tiny_encoder(), HIDDEN_SIZE, models_settings(**weights), CPU, torch.float32
    ).eval()


def flat_batch(*, labelled: bool = True) -> ModelBatch:
    builder = InputBuilder(tiny_tokenizer(), models_settings().layout)
    texts = [sentence(1, 2, 3), sentence(4), sentence(5, 6)]
    verdicts = [Verdict.V2, Verdict.V0, Verdict.V1]
    severities = [3, 0, 1]
    messages = [
        EncodedMessage(
            item_ids=(builder.encode_message_alone(MessageText(text=text)),),
            labels=MessageLabels(
                violations=(severity > 0,), severities=(severity,), verdict=verdict
            )
            if labelled
            else None,
        )
        for text, verdict, severity in zip(texts, verdicts, severities, strict=True)
    ]
    return PaddingCollator(PAD_ID).collate(messages)


def test_forward_returns_a_severity_score_and_four_verdict_logits_per_message() -> None:
    output = build_baseline()(flat_batch())
    assert output.severity_scores.shape == (3,)
    assert output.verdict_logits.shape == (3, 4)


def test_the_loss_is_the_severity_and_verdict_terms_with_no_violation_term() -> None:
    baseline = build_baseline(violation=5.0, severity=2.0, verdict=3.0)
    batch = flat_batch()
    output = baseline(batch)
    losses = baseline.loss(output, batch)
    targets = batch.targets
    assert targets is not None
    clm = baseline.objective.severity(output.severity_scores, targets.severities)
    ce = F.cross_entropy(output.verdict_logits, targets.verdicts)
    assert losses.violation.item() == 0.0
    assert torch.allclose(losses.total, 2.0 * clm + 3.0 * ce)


def test_gradients_reach_the_encoder_both_heads_and_the_cutpoints() -> None:
    baseline = build_baseline()
    batch = flat_batch()
    baseline.loss(baseline(batch), batch).total.backward()
    assert baseline.encoder.encoder.embeddings.word_embeddings.weight.grad.abs().sum() > 0
    assert baseline.verdict_head.weight.grad.abs().sum() > 0
    assert baseline.severity_head.weight.grad.abs().sum() > 0
    assert baseline.objective.severity.bias.grad is not None


def test_predictions_are_on_the_grid_under_inference_mode_and_cite_nothing() -> None:
    prediction = build_baseline().predict(flat_batch(labelled=False))
    assert prediction.citation_rows is None
    assert prediction.verdicts.is_inference()
    for verdict, severity in zip(
        prediction.verdicts.tolist(), prediction.severities.tolist(), strict=True
    ):
        assert list(Verdict)[verdict].admits(severity)


def test_a_batch_with_several_items_per_message_is_rejected() -> None:
    builder = InputBuilder(tiny_tokenizer(), models_settings().layout)
    ids = builder.encode_message_alone(MessageText(text=sentence(1)))
    batch = PaddingCollator(PAD_ID).collate([EncodedMessage(item_ids=(ids, ids))])
    with pytest.raises(InvalidBatchError, match="one input per message"):
        build_baseline()(batch)
