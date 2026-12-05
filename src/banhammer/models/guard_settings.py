"""The `llama_guard` section of `params.yaml` and the views of `training` it shares (D42, D9)."""

from pathlib import Path

from pydantic import ConfigDict, Field, field_validator

from banhammer.core.settings import SettingsModel
from banhammer.models.constants import QUANTIZATION_TYPES, TORCH_DTYPES
from banhammer.models.settings import (
    BatchingSettings,
    CalibrationSettings,
    EncoderSpec,
    ValidationSplitSettings,
)


class TrainingSplitSettings(SettingsModel):
    """The keys of `training` the guard shares with the cross-encoder: the same setup per fold.

    The inner split, the calibration, the parent dropout and the data are those of `training`, so
    the two models train on the same rows and are validated on the same rows. The keys of the
    section the guard does not read are ignored.
    """

    model_config = ConfigDict(extra="ignore")

    data_dir: Path
    context_dropout: float = Field(ge=0, lt=1)
    min_calibration_rows: int = Field(gt=0)
    validation: ValidationSplitSettings
    calibration: CalibrationSettings


class LoraSettings(SettingsModel):
    """The LoRA adapter: rank, scaling, dropout and the linear layers it is attached to."""

    rank: int = Field(gt=0)
    alpha: int = Field(gt=0)
    dropout: float = Field(ge=0, lt=1)
    target_modules: tuple[str, ...] = Field(min_length=1)


class QuantizationSettings(SettingsModel):
    """The 4-bit load of the base model (QLoRA): the data type, double quantization, compute dtype.

    `compute_dtype` is also the dtype of the forward pass under autocast.
    """

    quant_type: str
    double_quant: bool
    compute_dtype: str

    @field_validator("quant_type")
    @classmethod
    def _quant_type_is_known(cls, name: str) -> str:
        if name not in QUANTIZATION_TYPES:
            message = f"quant_type must be one of {sorted(QUANTIZATION_TYPES)}, got {name!r}"
            raise ValueError(message)
        return name

    @field_validator("compute_dtype")
    @classmethod
    def _dtype_is_known(cls, name: str) -> str:
        if name not in TORCH_DTYPES:
            message = f"compute_dtype must be one of {sorted(TORCH_DTYPES)}, got {name!r}"
            raise ValueError(message)
        return name


class GuardTrainingSettings(SettingsModel):
    """AdamW over the adapter weights, early stopping on the validation verdict QWK (D26, D30).

    The optimizer takes a step every `accumulation_batches` micro-batches after `warmup_steps`
    steps of linear warm-up. With `gradient_checkpointing` the activations are recomputed in the
    backward pass, which is what lets an 8B model train on one 32 GB card.
    """

    learning_rate: float = Field(gt=0)
    weight_decay: float = Field(ge=0)
    warmup_steps: int = Field(ge=0)
    max_grad_norm: float = Field(gt=0)
    max_epochs: int = Field(gt=0)
    accumulation_batches: int = Field(gt=0)
    patience: int = Field(gt=0)
    min_delta: float = Field(ge=0)
    gradient_checkpointing: bool


class LlamaGuardSettings(SettingsModel):
    """The `llama_guard` section: the fine-tuned Llama Guard baseline (proposal 7.7).

    `model` is the pinned checkpoint (the all-zero revision is a placeholder the entry point
    refuses). `max_length` is the window of the whole input, the answer included;
    `context_max_tokens` is the longest tail of the parent kept. `batching.max_rows` is the
    micro-batch of training and `eval_max_rows` that of scoring.

    `max_hours` is the wall-clock limit of one process: training stops `scoring_reserve_hours`
    before it, so that the validation, calibration and test scoring that follow fit in the rest.
    `benchmark_steps` micro-batches are timed by `--benchmark`. The smoke run takes `smoke_steps`
    micro-batches of `smoke_max_rows` sequences and scores `smoke_pairs` test pairs, to find a
    bug in the pipeline before a paid run.
    """

    model: EncoderSpec
    output_dir: Path
    max_length: int = Field(gt=0)
    context_max_tokens: int = Field(gt=0)
    batching: BatchingSettings
    eval_max_rows: int = Field(gt=0)
    lora: LoraSettings
    quantization: QuantizationSettings
    training: GuardTrainingSettings
    max_hours: float = Field(gt=0)
    scoring_reserve_hours: float = Field(ge=0)
    benchmark_steps: int = Field(gt=0)
    benchmark_scoring_batches: int = Field(gt=0)
    smoke_steps: int = Field(gt=0)
    smoke_pairs: int = Field(gt=0)
    smoke_max_rows: int = Field(gt=0)

    @property
    def training_hours(self) -> float:
        """The wall-clock hours training may run: the limit less the scoring reserve."""
        return max(self.max_hours - self.scoring_reserve_hours, 0.0)
