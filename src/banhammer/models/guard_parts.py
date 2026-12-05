"""The collaborators every guard run needs, built from the settings: planner, scorer, trainer."""

from collections.abc import Callable
from dataclasses import dataclass, field

import torch
from torch import nn

from banhammer.models.batching import LengthGroupedBatcher
from banhammer.models.constants import TORCH_DTYPES
from banhammer.models.guard_batching import LeftPaddingCollator
from banhammer.models.guard_input_builder import GuardInputBuilder
from banhammer.models.guard_plan import GuardPlanner
from banhammer.models.guard_preparation import GuardScoringSet
from banhammer.models.guard_scorer import GuardScorer
from banhammer.models.guard_settings import LlamaGuardSettings, TrainingSplitSettings
from banhammer.models.guard_trainer import GuardTrainer
from banhammer.models.joint_decoder import JointDecoder
from banhammer.models.run_record import RunRecord
from banhammer.models.settings import BatchingSettings
from banhammer.models.validation_metric import verdict_quadratic_kappa


@dataclass(frozen=True)
class GuardRunSettings:
    """The sections a guard run reads, the seed of the `core` section and what the run records."""

    guard: LlamaGuardSettings
    training: TrainingSplitSettings
    seed: int
    record: RunRecord = field(default_factory=RunRecord)


class GuardParts:
    """Builds the planner, the scorer and the trainer of a run from its settings.

    The fold run, the benchmark and the smoke run all take their parts from here, so they cannot
    drift apart: what the benchmark times is what the fold run runs.
    """

    def __init__(
        self, run: GuardRunSettings, builder: GuardInputBuilder, device: torch.device
    ) -> None:
        """Take the settings, the input builder and the device."""
        self._run = run
        self._builder = builder
        self._device = device
        self._autocast_dtype = TORCH_DTYPES[run.guard.quantization.compute_dtype]

    def planner(self) -> GuardPlanner:
        """The planner of a fold."""
        return GuardPlanner(self._run.training, self._builder, self._run.guard.max_length)

    def scorer(self) -> GuardScorer:
        """The scorer, which batches `eval_max_rows` prompts at a time."""
        batching = BatchingSettings(
            max_rows=self._run.guard.eval_max_rows,
            chunk_factor=self._run.guard.batching.chunk_factor,
        )
        return GuardScorer(
            self._builder.vocabulary,
            LengthGroupedBatcher(batching),
            self._device,
            self._autocast_dtype,
        )

    def trainer(self) -> GuardTrainer:
        """The trainer, which takes micro-batches of `batching.max_rows` sequences."""
        return GuardTrainer(
            self._run.guard.training,
            LengthGroupedBatcher(self._run.guard.batching),
            LeftPaddingCollator(self._builder.vocabulary.pad_id),
            self._device,
            self._autocast_dtype,
        )

    def validation_score(
        self, scorer: GuardScorer, validation: GuardScoringSet
    ) -> Callable[[nn.Module], float]:
        """The score early stopping watches: the verdict QWK of the decoded validation verdicts."""
        gold = torch.tensor([item.verdict.ordinal for item in validation.examples])
        decoder = JointDecoder()

        def score(model: nn.Module) -> float:
            scores = scorer.score(model, validation.prompts)
            decision = decoder.decode_pairs(scores.pair_log_probabilities)
            return verdict_quadratic_kappa(gold, decision.verdicts)

        return score
