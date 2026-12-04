"""What a training run reports: one record per epoch and the outcome of the run."""

from pydantic import Field

from banhammer.models.records import ModelsRecord


class EpochRecord(ModelsRecord):
    """The means of one epoch's training losses and the validation score at its end.

    `validation_qwk` is `None` when the kappa is undefined on the validation rows.
    `learning_rate` is the rate the last optimizer step of the epoch was taken at.
    """

    epoch: int = Field(ge=1)
    train_loss: float
    violation_loss: float
    severity_loss: float
    verdict_loss: float
    validation_qwk: float | None
    learning_rate: float


class TrainingOutcome(ModelsRecord):
    """The epochs that ran and which one the model was restored to.

    `best_epoch` is the epoch of the checkpoint kept, `best_validation_qwk` its score (`None`
    when undefined every epoch) and `stopped_early` is true when patience ran out, including on
    the last epoch allowed by `training.max_epochs`.
    """

    epochs: tuple[EpochRecord, ...] = Field(min_length=1)
    best_epoch: int = Field(ge=1)
    best_validation_qwk: float | None
    stopped_early: bool
