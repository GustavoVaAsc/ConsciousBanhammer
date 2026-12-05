"""The reports of the model trained on all the data, which no test set evaluates."""

from banhammer.models.guard_outcome import GuardOutcome
from banhammer.models.guard_preparation import GuardLengthReport
from banhammer.models.records import ModelsRecord
from banhammer.models.temperature import Calibration
from banhammer.models.training_outcome import TrainingOutcome
from banhammer.models.training_store import TrainingDataDigest


class AllDataProvenance(ModelsRecord):
    """Where an all-data model comes from: its base, its input format and the data it saw.

    `kind` is the model kind (`rule_conditioned`, `flat` or `qlora`), `base_model` and
    `base_revision` the pinned checkpoint it started from, `format_version` the version of the
    input and answer format it was trained on (a change of format makes older weights unusable)
    and `training_data` the sha256 of the two files of `TrainingData`.
    """

    kind: str
    base_model: str
    base_revision: str
    format_version: str
    training_data: TrainingDataDigest
    seed: int


class AllDataSizes(ModelsRecord):
    """The rows of an all-data run: unique pairs, the inner split and what it left out.

    `n_pairs` are the unique pairs of the data. The rows dropped by the inner split are as in
    `FoldReport`.
    """

    n_pairs: int
    n_train: int
    n_validation: int
    n_dropped_by_inner_split: int
    n_dropped_synthetic_by_inner_split: int


class AllDataReport(AllDataProvenance):
    """What the cross-encoder or flat baseline all-data run did.

    The model has no test set and writes no predictions: its quality is the cross-validated
    estimate of the folds, not a measurement of its own.
    """

    sizes: AllDataSizes
    outcome: TrainingOutcome
    calibration: Calibration


class GuardAllDataReport(AllDataProvenance):
    """What the guard's all-data run did, with the fit of its rows to the window.

    The model has no test set and writes no predictions: its quality is the cross-validated
    estimate of the folds, not a measurement of its own.
    """

    sizes: AllDataSizes
    lengths: tuple[GuardLengthReport, ...]
    outcome: GuardOutcome
    calibration: Calibration
    elapsed_seconds: float
