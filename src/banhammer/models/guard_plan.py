"""The plan of a guard run on one fold: the rows, the inner split and the encoded inputs."""

from dataclasses import dataclass

import numpy as np

from banhammer.models.errors import CalibrationError, TrainingDataError
from banhammer.models.guard_input_builder import GuardInputBuilder
from banhammer.models.guard_preparation import GuardFoldInputs, GuardFoldPreparer
from banhammer.models.guard_settings import TrainingSplitSettings
from banhammer.models.inner_split import InnerSplit, InnerSplitter
from banhammer.models.training_records import FoldData, TrainingData


@dataclass(frozen=True)
class GuardPlan:
    """Everything a run of the guard on a fold needs before it touches a model."""

    rows: FoldData
    split: InnerSplit
    inputs: GuardFoldInputs


class GuardPlanner:
    """Splits the training rows of a fold as the cross-encoder's run does, and encodes them.

    The split is the one of `InnerSplitter` with the same shares and the same random stream, so
    the guard trains on the rows the cross-encoder trains on and is validated on its validation
    rows, all of them: a message that does not fit the window loses its end (see
    `GuardFoldPreparer`) and no row is left out. A fold whose validation set is too small to fit a
    temperature is refused before any model is loaded.
    """

    def __init__(
        self, training: TrainingSplitSettings, builder: GuardInputBuilder, window: int
    ) -> None:
        """Take the shared training settings, the input builder and the window."""
        self._training = training
        self._builder = builder
        self._window = window

    def plan(self, data: TrainingData, fold: int, rng: np.random.Generator) -> GuardPlan:
        """The plan of `fold`.

        Raises:
            TrainingDataError: The fold does not exist or has no test rows.
            InnerSplitError: The training rows cannot be split into training and validation.
            CalibrationError: The validation set has fewer than `min_calibration_rows` rows.
            GuardInputTooLongError: The rules of a ruleset leave no room for a message token.
        """
        rows = data.fold(fold)
        if not rows.test:
            message = f"fold {fold} has no test rows"
            raise TrainingDataError(message)
        return self._plan_rows(rows, f"fold {fold}", rng)

    def plan_all_data(self, data: TrainingData, rng: np.random.Generator) -> GuardPlan:
        """The plan of the model trained on every unique pair, which has no test rows.

        Raises:
            InnerSplitError: The rows cannot be split into training and validation.
            CalibrationError: The validation set has fewer than `min_calibration_rows` rows.
            GuardInputTooLongError: The rules of a ruleset leave no room for a message token.
        """
        return self._plan_rows(data.all_data(), "all data", rng)

    def _plan_rows(self, rows: FoldData, label: str, rng: np.random.Generator) -> GuardPlan:
        split = InnerSplitter(self._training.validation, rng).split(rows.train)
        self._require_enough(label, len(split.validation))
        inputs = GuardFoldPreparer(self._builder, rows.rulesets, self._window).prepare(rows, split)
        return GuardPlan(rows=rows, split=split, inputs=inputs)

    def _require_enough(self, label: str, validation_rows: int) -> None:
        minimum = self._training.min_calibration_rows
        if validation_rows < minimum:
            message = (
                f"{label}: the inner validation set has {validation_rows} rows, fewer than "
                f"the {minimum} that training.min_calibration_rows asks for"
            )
            raise CalibrationError(message)
