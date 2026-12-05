import numpy as np
import pytest
import torch

from banhammer.core.constants import Verdict
from banhammer.models.batching import LengthGroupedBatcher
from banhammer.models.guard_batching import LeftPaddingCollator
from banhammer.models.guard_loss import AnswerLoss
from banhammer.models.guard_preparation import GuardFoldPreparer
from banhammer.models.guard_trainer import GuardTrainer
from banhammer.models.inner_split import InnerSplit
from banhammer.models.settings import BatchingSettings
from banhammer.models.training_records import FoldData, TrainingExample
from guard_tiny import EOT_ID, tiny_llama
from models_guard import builder, run_settings
from models_guard import example as guard_example
from models_guard import ruleset as guard_ruleset

peft = pytest.importorskip("peft")


def guard_loss(probabilities: tuple[float, float]) -> torch.Tensor:
    rows: list[TrainingExample] = [
        guard_example(
            label=(verdict, severity), rule_positions=positions, ruleset_id="demo"
        ).model_copy(update={"inclusion_probability": probability})
        for (verdict, severity, positions), probability in zip(
            ((Verdict.V2, 3, (1,)), (Verdict.V0, 0, ())), probabilities, strict=True
        )
    ]
    definition = guard_ruleset()
    inputs = GuardFoldPreparer(builder(), {"demo": definition}, 700).prepare(
        FoldData(fold=1, train=tuple(rows), test=(), rulesets={"demo": definition}),
        InnerSplit(train=tuple(rows), validation=(), dropped=0, dropped_synthetic=0),
    )
    trainer = GuardTrainer(
        run_settings().guard.training,
        LengthGroupedBatcher(BatchingSettings(max_rows=8, chunk_factor=2)),
        LeftPaddingCollator(EOT_ID),
        torch.device("cpu"),
        torch.float32,
    )
    (batch,) = trainer.batches(inputs.train, np.random.default_rng(0), 0.0)
    torch.manual_seed(0)
    with torch.no_grad():
        logits = tiny_llama()(
            input_ids=batch.input_ids,
            attention_mask=batch.attention_mask,
            position_ids=batch.position_ids,
            logits_to_keep=batch.keep,
        ).logits
    return AnswerLoss()(logits, batch)


def test_the_importance_weight_of_a_row_does_not_change_the_guard_loss() -> None:
    assert torch.allclose(guard_loss((1.0, 1.0)), guard_loss((0.001, 1.0)))
