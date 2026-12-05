import torch

from banhammer.core.constants import Verdict
from banhammer.models.batching import PaddingCollator
from banhammer.models.example_encoder import ExampleEncoder
from banhammer.models.input_builder import InputBuilder
from banhammer.models.multi_task_loss import MultiTaskLoss
from banhammer.models.settings import LossWeights
from models_tiny import PAD_ID, models_settings, tiny_tokenizer
from models_training import example, ruleset


def cross_encoder_loss(probabilities: tuple[float, float]) -> torch.Tensor:
    encoder = ExampleEncoder(
        InputBuilder(tiny_tokenizer(), models_settings().layout),
        {"r1": ruleset("r1", rule_count=3)},
        flat=False,
    )
    messages = [
        encoder.encode(
            example(
                pair_id=f"r1-m{index}",
                verdict=verdict,
                severity=severity,
                inclusion_probability=probability,
            )
        ).with_context
        for index, (verdict, severity, probability) in enumerate(
            zip((Verdict.V2, Verdict.V0), (2, 0), probabilities, strict=True)
        )
    ]
    batch = PaddingCollator(PAD_ID).collate(messages)
    assert batch.targets is not None
    rows = batch.input_ids.shape[0]
    generator = torch.Generator().manual_seed(0)
    breakdown = MultiTaskLoss(LossWeights(violation=1.0, severity=1.0, verdict=1.0))(
        torch.randn(rows, generator=generator),
        torch.randn(2, 4, generator=generator),
        batch.targets,
        torch.randn(rows, generator=generator),
    )
    return breakdown.total


def test_the_importance_weight_of_a_row_does_not_change_the_cross_encoder_loss() -> None:
    assert torch.allclose(cross_encoder_loss((1.0, 1.0)), cross_encoder_loss((0.001, 1.0)))
