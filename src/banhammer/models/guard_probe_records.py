"""What the benchmark and the smoke run of the guard report."""

from pydantic import Field

from banhammer.models.guard_preparation import GuardLengthReport
from banhammer.models.records import ModelsRecord


class TrainingProbe(ModelsRecord):
    """The timed training micro-batches with gradient checkpointing on or off.

    `out_of_memory` is true when the card ran out of memory, and the rates are then `None`.
    Memory is `None` off CUDA.
    """

    gradient_checkpointing: bool
    out_of_memory: bool
    sequences_per_second: float | None
    tokens_per_second: float | None
    peak_memory_gib: float | None


class ScoringProbe(ModelsRecord):
    """The timed scoring of prompts, with the cited rule: rate and peak memory."""

    sequences_per_second: float
    peak_memory_gib: float | None


class BenchmarkReport(ModelsRecord):
    """The measured speed and memory of a fold's run and what it implies for its time and cost.

    The estimate is the time of the configured `training.gradient_checkpointing` mode over the
    fold's real training rows and epochs, plus scoring the validation rows once per epoch, for
    the calibration, and the test rows. It assumes no early stopping, so it is an upper bound.
    `price_per_hour` and the cost are `None` unless a price was given.
    """

    fold: int
    window: int
    micro_batch_rows: int
    accumulation_batches: int
    device: str
    n_train: int
    n_validation: int
    n_test: int
    epochs: int
    lengths: tuple[GuardLengthReport, ...]
    training: tuple[TrainingProbe, ...]
    scoring: ScoringProbe
    estimated_training_hours: float | None
    estimated_scoring_hours: float
    estimated_fold_hours: float | None
    max_hours: float
    exceeds_max_hours: bool | None
    price_per_hour: float | None
    estimated_fold_cost: float | None


class SmokeReport(ModelsRecord):
    """What a smoke run did: the losses of its steps and the predictions of a few pairs.

    The predictions are those of a model trained for a handful of steps and mean nothing; the
    run shows that every stage of the pipeline works.
    """

    fold: int
    steps: int = Field(ge=1)
    first_loss: float
    last_loss: float
    validation_rows: int
    validation_qwk: float | None
    test_rows: int
    cited_rows: int
    off_grid_share: float
    adapter_round_trip: bool
    peak_memory_gib: float | None
    elapsed_seconds: float
