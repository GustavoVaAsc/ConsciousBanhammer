"""The record of a run: its log, its environment and its timing, never any message text (H12)."""

import hashlib
import importlib.metadata
import logging
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Self

import torch

from banhammer.models.constants import (
    ENVIRONMENT_FILE_NAME,
    GIT_COMMIT_FILE_NAME,
    LOCK_FILE_NAME,
    NVIDIA_SMI_COMMAND,
    NVIDIA_SMI_TIMEOUT_SECONDS,
    RUN_LOG_FILE_NAME,
    RUN_LOG_FORMAT,
    SECONDS_PER_HOUR,
    TELEMETRY_PACKAGES,
    TIMING_FILE_NAME,
    UNKNOWN,
)
from banhammer.models.records import ModelsRecord
from banhammer.models.training_store import TrainingDataDigest


class RunEnvironment(ModelsRecord):
    """Where and with what a run happened: the card, the libraries, the code and the data.

    A field is `None` when it cannot be read on this machine (no GPU, a package not installed).
    `git_commit` is read from the file `GIT_COMMIT` that `push_to_pod.sh` writes beside the code
    (the pod holds no repository), `uv_lock_sha256` is of the `uv.lock` beside it.
    """

    gpu_name: str | None
    driver_version: str | None
    cuda_version: str | None
    torch_version: str | None
    transformers_version: str | None
    peft_version: str | None
    bitsandbytes_version: str | None
    uv_lock_sha256: str | None
    git_commit: str
    model_id: str
    model_revision: str
    training_data: TrainingDataDigest
    seed: int


class RunTiming(ModelsRecord):
    """The seconds of each phase of a run, the total and the estimated cost.

    The total includes the seconds added from before the run (`RunRecorder.add_seconds`), and the
    cost is of that total.
    """

    phases: dict[str, float]
    total_seconds: float
    price_per_hour: float | None
    estimated_cost_usd: float | None


@dataclass(frozen=True)
class RunRecord:
    """What a run records besides its log: the environment, if known, and the hourly price.

    `startup_seconds` is the time the process spent before the first run (checks, snapshot,
    tokenizer, data), which the run adds to its `setup` phase once.
    """

    environment: RunEnvironment | None = None
    price_per_hour: float | None = None
    startup_seconds: float = 0.0


class EnvironmentCollector:
    """Reads the environment of this process: card, driver, libraries, lock file and commit."""

    def __init__(self, directory: Path) -> None:
        """Take the directory that holds `uv.lock` and `GIT_COMMIT` (the working directory)."""
        self._directory = directory

    def collect(
        self, model_id: str, model_revision: str, training_data: TrainingDataDigest, seed: int
    ) -> RunEnvironment:
        """The environment, with the model and the data the run is about."""
        cuda = torch.cuda.is_available()
        versions = {name: self._version(name) for name in TELEMETRY_PACKAGES}
        return RunEnvironment(
            gpu_name=torch.cuda.get_device_name(0) if cuda else None,
            driver_version=self._driver_version() if cuda else None,
            cuda_version=torch.version.cuda,
            torch_version=versions["torch"],
            transformers_version=versions["transformers"],
            peft_version=versions["peft"],
            bitsandbytes_version=versions["bitsandbytes"],
            uv_lock_sha256=self._lock_digest(),
            git_commit=self._commit(),
            model_id=model_id,
            model_revision=model_revision,
            training_data=training_data,
            seed=seed,
        )

    @staticmethod
    def _version(package: str) -> str | None:
        try:
            return importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            return None

    @staticmethod
    def _driver_version() -> str | None:
        try:
            result = subprocess.run(  # noqa: S603
                NVIDIA_SMI_COMMAND,
                capture_output=True,
                text=True,
                check=False,
                timeout=NVIDIA_SMI_TIMEOUT_SECONDS,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        lines = result.stdout.strip().splitlines()
        return lines[0].strip() if result.returncode == 0 and lines else None

    def _lock_digest(self) -> str | None:
        path = self._directory / LOCK_FILE_NAME
        return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None

    def _commit(self) -> str:
        path = self._directory / GIT_COMMIT_FILE_NAME
        return path.read_text(encoding="utf-8").strip() if path.is_file() else UNKNOWN


class RunRecorder:
    """Keeps `run.log`, `environment.json` and `timing.json` in the directory of one run.

    Used as a context manager around the run: entering starts a tee of all logging into
    `run.log` (the root logger, at INFO at least) and writes the environment when it is known;
    leaving stops the tee and writes `timing.json`, even when the run failed, with the seconds of
    each phase named with `phase` and the cost at the hourly price when one was given. Nothing
    here sees a message: the log carries what the code logs (ids and counts, H12) and the
    libraries' own lines.
    """

    def __init__(self, directory: Path, record: RunRecord) -> None:
        """Take the run directory, which must exist, and what to record."""
        self._directory = directory
        self._record = record
        self._phases: dict[str, float] = {}
        self._outside_seconds = 0.0
        self._handler: logging.FileHandler | None = None
        self._previous_level = logging.NOTSET
        self._start = 0.0

    def __enter__(self) -> Self:
        """Start the log and write the environment."""
        self._start = time.monotonic()
        root = logging.getLogger()
        self._handler = logging.FileHandler(self._directory / RUN_LOG_FILE_NAME, encoding="utf-8")
        self._handler.setLevel(logging.INFO)
        self._handler.setFormatter(logging.Formatter(RUN_LOG_FORMAT))
        self._previous_level = root.level
        if root.level == logging.NOTSET or root.level > logging.INFO:
            root.setLevel(logging.INFO)
        root.addHandler(self._handler)
        if self._record.environment is not None:
            self._write(ENVIRONMENT_FILE_NAME, self._record.environment)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Stop the log and write the timing."""
        total = time.monotonic() - self._start + self._outside_seconds
        price = self._record.price_per_hour
        self._write(
            TIMING_FILE_NAME,
            RunTiming(
                phases=dict(self._phases),
                total_seconds=total,
                price_per_hour=price,
                estimated_cost_usd=None if price is None else price * total / SECONDS_PER_HOUR,
            ),
        )
        root = logging.getLogger()
        if self._handler is not None:
            root.removeHandler(self._handler)
            self._handler.close()
            self._handler = None
        root.setLevel(self._previous_level)

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        """Add the seconds spent in the block to the phase `name`."""
        start = time.monotonic()
        try:
            yield
        finally:
            self._phases[name] = self._phases.get(name, 0.0) + time.monotonic() - start

    def add_seconds(self, name: str, seconds: float) -> None:
        """Add seconds spent before the block (the start-up, the planning) to phase `name`.

        They count in the total too, so the phases add up to the time billed and the cost is
        the one of the whole process.
        """
        self._phases[name] = self._phases.get(name, 0.0) + seconds
        self._outside_seconds += seconds

    def _write(self, name: str, record: ModelsRecord) -> None:
        (self._directory / name).write_text(
            record.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
