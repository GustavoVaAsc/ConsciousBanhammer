"""The `models` and `benchmark` sections of `params.yaml` (D7, D16, D18, D25, D26)."""

from pathlib import Path

import torch
from pydantic import ConfigDict, Field, field_validator

from banhammer.core.constants import COMMIT_HASH_PATTERN
from banhammer.core.settings import SettingsModel
from banhammer.models.constants import (
    ATTENTION_IMPLEMENTATIONS,
    PLACEHOLDER_REVISION,
    TORCH_DTYPES,
)


class LossWeights(SettingsModel):
    """The lambdas of L = l1 * BCE + l2 * CLM + l3 * CE (doc 6.1); they are set on the CV folds."""

    violation: float = Field(ge=0)
    severity: float = Field(ge=0)
    verdict: float = Field(ge=0)


class InputLayoutSettings(SettingsModel):
    """The token budgets of the input layout (doc 4.5, D16)."""

    max_length: int = Field(gt=0)
    context_max_tokens: int = Field(gt=0)


class KeywordSettings(SettingsModel):
    """How the keyword matcher folds text (D10)."""

    repeat_fold_min: int = Field(ge=2)
    whole_word: bool


class BatchingSettings(SettingsModel):
    """How messages are grouped into batches (D25).

    A batch holds at most `max_rows` rows. With a generator the messages are first shuffled and
    cut into chunks of `chunk_factor * max_rows` messages, and each chunk is length-grouped on
    its own, so batches differ between epochs but still hold rows of similar length.
    """

    max_rows: int = Field(gt=0)
    chunk_factor: int = Field(gt=0)


class ModelsSettings(SettingsModel):
    """The `models` section of `params.yaml`."""

    loss: LossWeights
    layout: InputLayoutSettings
    batching: BatchingSettings
    keywords: KeywordSettings
    head_dropout: float = Field(ge=0, lt=1)


class EncoderSpec(SettingsModel):
    """One encoder of the D26 comparison at a pinned commit.

    The all-zero revision marks an encoder whose commit nobody has pinned yet. `attention` is the
    implementation to load it with: `sdpa`, or `eager` for the architectures that lack SDPA
    (DeBERTa-v2, the base of both mDeBERTa models).
    """

    model: str = Field(min_length=1)
    revision: str = Field(pattern=COMMIT_HASH_PATTERN)
    attention: str

    @field_validator("attention")
    @classmethod
    def _attention_is_known(cls, name: str) -> str:
        if name not in ATTENTION_IMPLEMENTATIONS:
            message = f"attention must be one of {sorted(ATTENTION_IMPLEMENTATIONS)}, got {name!r}"
            raise ValueError(message)
        return name

    @property
    def is_pinned(self) -> bool:
        """Whether the revision is a real commit and not the placeholder."""
        return self.revision != PLACEHOLDER_REVISION


class LengthProfile(SettingsModel):
    """Sample token lengths of the three segments of an input; a draw picks one at random.

    Fill each list with quantiles of the real lengths, so the draw follows the real distribution.
    A parent length of 0 is a message without a parent.
    """

    message: tuple[int, ...] = Field(min_length=1)
    parent: tuple[int, ...] = Field(min_length=1)
    rule: tuple[int, ...] = Field(min_length=1)

    @field_validator("message", "rule")
    @classmethod
    def _lengths_are_positive(cls, lengths: tuple[int, ...]) -> tuple[int, ...]:
        if min(lengths) < 1:
            message = "token lengths of a message and a rule must be at least 1"
            raise ValueError(message)
        return lengths

    @field_validator("parent")
    @classmethod
    def _parent_lengths_are_not_negative(cls, lengths: tuple[int, ...]) -> tuple[int, ...]:
        if min(lengths) < 0:
            message = "token lengths of a parent must not be negative"
            raise ValueError(message)
        return lengths


class PrecisionSettings(SettingsModel):
    """The precision recipe of a run: the dtype of the weights and the one of the forward pass.

    The recipe is fp32 master weights (`dtype`) with the forward pass under autocast in
    `autocast_dtype` (bf16).
    """

    dtype: str
    autocast_dtype: str

    @field_validator("dtype", "autocast_dtype")
    @classmethod
    def _dtype_is_known(cls, name: str) -> str:
        if name not in TORCH_DTYPES:
            message = f"dtype must be one of {sorted(TORCH_DTYPES)}, got {name!r}"
            raise ValueError(message)
        return name

    @property
    def torch_dtype(self) -> torch.dtype:
        """The torch dtype of the weights, named by `dtype` (float32: the master weights)."""
        return TORCH_DTYPES[self.dtype]

    @property
    def torch_autocast_dtype(self) -> torch.dtype:
        """The torch dtype the forward pass runs in under autocast, named by `autocast_dtype`."""
        return TORCH_DTYPES[self.autocast_dtype]


class BenchmarkSettings(PrecisionSettings):
    """The `benchmark` section: the fixed-step throughput run of the encoders (D25, D26, D27)."""

    output_dir: Path
    converted_dir: Path
    encoders: tuple[EncoderSpec, ...] = Field(min_length=1)
    steps: int = Field(gt=0)
    warmup_steps: int = Field(ge=0)
    messages_per_step: int = Field(gt=0)
    items_per_message: int = Field(gt=0)
    learning_rate: float = Field(gt=0)
    violation_share: float = Field(ge=0, le=1)
    lengths: LengthProfile

    @field_validator("converted_dir")
    @classmethod
    def _converted_dir_stays_inside_the_repository(cls, directory: Path) -> Path:
        if directory.is_absolute() or ".." in directory.parts:
            message = f"converted_dir must be a relative path without '..', got {directory}"
            raise ValueError(message)
        return directory


class ValidationSplitSettings(SettingsModel):
    """The inner validation split of a fold's training rows (D42).

    `ruleset_share` of the training rulesets and `channel_share` of the training channels are set
    aside; validation rows are those of a set-aside ruleset in a set-aside channel, training rows
    those of neither, and the mixed rows are dropped, so no ruleset and no channel is on both
    sides, as in the outer split.
    """

    ruleset_share: float = Field(gt=0, lt=1)
    channel_share: float = Field(gt=0, lt=1)


class CalibrationSettings(SettingsModel):
    """Temperature scaling of the verdict logits (D9): the L-BFGS budget and the allowed range."""

    max_iterations: int = Field(gt=0)
    min_temperature: float = Field(gt=0, lt=1)
    max_temperature: float = Field(gt=1)


class TrainingLocationSettings(SettingsModel):
    """The one `training` key a stage that writes the training data reads: where they are."""

    model_config = ConfigDict(extra="ignore")

    data_dir: Path


class TrainingSettings(PrecisionSettings):
    """The `training` section: training one outer fold of the rule-conditioned model (D42, D26).

    Early stopping watches the verdict QWK on the inner validation rows (D26, D30) and stops after
    `patience` epochs without a gain of `min_delta`. The optimizer takes a step every
    `accumulation_batches` batches, after `warmup_steps` steps of linear warm-up. `context_dropout`
    is the share of training examples whose parent is left out in an epoch (doc 4.5). A fold whose
    inner validation set has fewer than `min_calibration_rows` rows is refused before it trains,
    because one temperature fitted on so few rows would be noise.
    """

    data_dir: Path
    output_dir: Path
    learning_rate: float = Field(gt=0)
    weight_decay: float = Field(ge=0)
    warmup_steps: int = Field(ge=0)
    max_grad_norm: float = Field(gt=0)
    max_epochs: int = Field(gt=0)
    accumulation_batches: int = Field(gt=0)
    patience: int = Field(gt=0)
    min_delta: float = Field(ge=0)
    context_dropout: float = Field(ge=0, lt=1)
    min_calibration_rows: int = Field(gt=0)
    validation: ValidationSplitSettings
    calibration: CalibrationSettings
