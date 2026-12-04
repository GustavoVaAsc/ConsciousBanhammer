"""The train, calibrate and predict cycle of one fold on synthetic data, on the CPU.

Functional module: command-line entry point, not a DVC stage.

    uv run python -m banhammer.models.synthetic_cycle --fold 1 --output-dir <dir>

It draws a synthetic ruleset cross-validation (`SyntheticTrainingData`), builds a tiny random
encoder with its own tokenizer (`SyntheticStack`) and runs `FoldRunner` on one fold, so the whole
path from training examples to the predictions the evaluation reads can be checked without labels,
a download or a GPU. It reads the `core`, `models` and `training` sections of `params.yaml`; the
values of `training` are tuned for real encoders, so a tiny one learns little with them: the
learning rate and the epoch limit can be overridden on the command line for a smoke run. The
predictions mean nothing.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

import torch

from banhammer.core.seeding import Seeder
from banhammer.core.settings import SeedSettings, StageParams
from banhammer.core.stage_runtime import start_stage
from banhammer.models.constants import FIRST_FOLD, SYNTHETIC_DATA_STREAM, ModelKind
from banhammer.models.fold_runner import FoldReport, FoldRunner, RunSettings
from banhammer.models.input_builder import InputBuilder
from banhammer.models.settings import ModelsSettings, TrainingSettings
from banhammer.models.synthetic_stack import SyntheticStack
from banhammer.models.synthetic_training_data import SyntheticSpec, SyntheticTrainingData

SYNTHETIC_DIRECTORY = "synthetic"
SYNTHETIC_STUDY = SyntheticSpec(
    n_folds=3, n_rulesets=9, n_channels=15, messages_per_ruleset=120, positive_share=0.5
)


class Params(StageParams):
    """The `params.yaml` sections the synthetic cycle reads."""

    core: SeedSettings
    models: ModelsSettings
    training: TrainingSettings


def main(argv: Sequence[str] | None = None) -> FoldReport:
    """Run the cycle on one synthetic fold and return its report."""
    parser = argparse.ArgumentParser(description="Train, calibrate and predict one synthetic fold.")
    parser.add_argument("--fold", type=int, default=FIRST_FOLD)
    parser.add_argument(
        "--kind", type=ModelKind, choices=list(ModelKind), default=ModelKind.RULE_CONDITIONED
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    arguments = parser.parse_args(argv)
    params = start_stage(Params)
    overrides = {
        name: value
        for name, value in (
            ("learning_rate", arguments.learning_rate),
            ("max_epochs", arguments.max_epochs),
        )
        if value is not None
    }
    training = TrainingSettings.model_validate(params.training.model_dump() | overrides)
    stack = SyntheticStack()
    seeder = Seeder(params.core.seed)
    data = SyntheticTrainingData(
        stack.words(), seeder.numpy_generator(SYNTHETIC_DATA_STREAM)
    ).build(SYNTHETIC_STUDY)
    runner = FoldRunner(
        RunSettings(training=training, models=params.models, seed=params.core.seed),
        InputBuilder(stack.tokenizer(), params.models.layout),
        stack.encoder,
        torch.device("cpu"),
        arguments.kind,
    )
    output_dir = arguments.output_dir or training.output_dir / SYNTHETIC_DIRECTORY
    return runner.run(data, arguments.fold, output_dir)


if __name__ == "__main__":
    main()
