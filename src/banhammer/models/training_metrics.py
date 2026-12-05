"""The training metrics of a fold, logged through DVCLive (D5)."""

from collections.abc import Mapping
from pathlib import Path
from types import TracebackType
from typing import Self

from dvclive.live import Live

from banhammer.models.constants import STEPS_DIRECTORY_NAME
from banhammer.models.errors import MetricsClosedError
from banhammer.models.training_outcome import EpochRecord


class DvcLiveMetrics:
    """Logs one `EpochRecord` per epoch and a summary to a DVCLive directory.

    Use it as a context manager: leaving the block writes the summary file (`metrics.json`). Only
    the summary and the plots are written, with no `dvc.yaml` and no experiment, because the
    pipeline's own `dvc.yaml` declares the directory and `dvc exp run` saves the experiment. The
    loss and learning rate of every optimizer step go to a second DVCLive run in the `steps`
    subdirectory, so the epoch plots keep their own axis.
    """

    def __init__(self, directory: Path) -> None:
        """Take the directory DVCLive writes to; it is created when the block is entered."""
        self._directory = directory
        self._live: Live | None = None
        self._steps: Live | None = None
        self._step_count = 0

    def __enter__(self) -> Self:
        """Open the DVCLive runs of the epochs and of the steps."""
        self._live = Live(str(self._directory), save_dvc_exp=False, dvcyaml=False)
        self._steps = Live(
            str(self._directory / STEPS_DIRECTORY_NAME), save_dvc_exp=False, dvcyaml=False
        )
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Write the summary and close the run."""
        for live in (self._steps, self._live):
            if live is not None:
                # https://dvc.org/doc/dvclive/live: Live is untyped
                live.__exit__(exc_type, exc_value, traceback)  # type: ignore[no-untyped-call]
        self._live = None
        self._steps = None

    def log_step(self, loss: float, learning_rate: float) -> None:
        """Log the mean loss of the micro-batches of an optimizer step and the rate it used."""
        if self._steps is None:
            message = "DvcLiveMetrics must be used as a context manager"
            raise MetricsClosedError(message)
        self._step_count += 1
        self._steps.step = self._step_count
        self._steps.log_metric("train/step_loss", loss)
        self._steps.log_metric("learning_rate", learning_rate)

    def log_epoch(self, record: EpochRecord) -> None:
        """Log the losses, the validation kappa (if defined) and the learning rate of an epoch."""
        live = self._open()
        live.log_metric("train/loss", record.train_loss)
        live.log_metric("train/violation_loss", record.violation_loss)
        live.log_metric("train/severity_loss", record.severity_loss)
        live.log_metric("train/verdict_loss", record.verdict_loss)
        live.log_metric("learning_rate", record.learning_rate)
        if record.validation_qwk is not None:
            live.log_metric("validation/qwk", record.validation_qwk)
        # https://dvc.org/doc/dvclive/live/next_step: Live is untyped
        live.next_step()  # type: ignore[no-untyped-call]

    def log_values(self, values: Mapping[str, float]) -> None:
        """Log one step of named values (the guard's epoch) and move to the next step."""
        live = self._open()
        for name, value in values.items():
            live.log_metric(name, value)
        # https://dvc.org/doc/dvclive/live/next_step: Live is untyped
        live.next_step()  # type: ignore[no-untyped-call]

    def log_summary(self, values: Mapping[str, float]) -> None:
        """Log values of the whole run (the best score, the temperature) with no plot."""
        live = self._open()
        for name, value in values.items():
            live.log_metric(name, value, plot=False)

    def _open(self) -> Live:
        if self._live is None:
            message = "DvcLiveMetrics must be used as a context manager"
            raise MetricsClosedError(message)
        return self._live
