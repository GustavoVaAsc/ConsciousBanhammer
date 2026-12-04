"""The training metrics of a fold, logged through DVCLive (D5)."""

from collections.abc import Mapping
from pathlib import Path
from types import TracebackType
from typing import Self

from dvclive.live import Live

from banhammer.models.errors import MetricsClosedError
from banhammer.models.training_outcome import EpochRecord


class DvcLiveMetrics:
    """Logs one `EpochRecord` per epoch and a summary to a DVCLive directory.

    Use it as a context manager: leaving the block writes the summary file (`metrics.json`). Only
    the summary and the plots are written, with no `dvc.yaml` and no experiment, because the
    pipeline's own `dvc.yaml` declares the directory and `dvc exp run` saves the experiment.
    """

    def __init__(self, directory: Path) -> None:
        """Take the directory DVCLive writes to; it is created when the block is entered."""
        self._directory = directory
        self._live: Live | None = None

    def __enter__(self) -> Self:
        """Open the DVCLive run."""
        self._live = Live(str(self._directory), save_dvc_exp=False, dvcyaml=False)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Write the summary and close the run."""
        if self._live is not None:
            # https://dvc.org/doc/dvclive/live: Live is untyped
            self._live.__exit__(exc_type, exc_value, traceback)  # type: ignore[no-untyped-call]
            self._live = None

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
