"""What a guard training run reports: one record per epoch and the outcome of the run."""

from pydantic import Field

from banhammer.models.records import ModelsRecord


class GuardEpochRecord(ModelsRecord):
    """The weighted mean answer loss of an epoch, the validation score at its end and its size.

    `validation_qwk` is `None` when the kappa is undefined on the validation rows. `partial` is
    true for an epoch the wall-clock limit cut short; `optimizer_steps` are those it took.
    """

    epoch: int = Field(ge=1)
    train_loss: float
    validation_qwk: float | None
    learning_rate: float
    optimizer_steps: int = Field(ge=0)
    partial: bool


class GuardOutcome(ModelsRecord):
    """The epochs that ran and which one the adapter was restored to.

    `timed_out` is true when the wall-clock limit ended training before the epochs or the patience
    did; the adapter is then the best of the epochs scored, the last partial one included.
    """

    epochs: tuple[GuardEpochRecord, ...] = Field(min_length=1)
    best_epoch: int = Field(ge=1)
    best_validation_qwk: float | None
    stopped_early: bool
    timed_out: bool
