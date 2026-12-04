"""Stage "split_invariants": run the split invariant suite and block the pipeline if it fails."""

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from banhammer.core.atomic_write import atomic_destination
from banhammer.pairing.errors import SplitInvariantError

if TYPE_CHECKING:
    import pytest

logger = logging.getLogger(__name__)

PYTEST_ARGUMENTS = ("-q", "-p", "no:cacheprovider", "-n", "0")


class InvariantReport(BaseModel):
    """The tests of the suite that passed, written once every one of them did."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    passed: tuple[str, ...]


class OutcomeRecorder:
    """A pytest plugin that keeps the outcome of every test, so a skip cannot pass unnoticed."""

    def __init__(self) -> None:
        """Start with no outcome."""
        self.outcomes: dict[str, str] = {}

    def pytest_runtest_logreport(self, report: "pytest.TestReport") -> None:
        """Record the outcome of a test's call, and any setup or teardown that did not pass."""
        if report.when == "call" or report.outcome != "passed":
            self.outcomes[report.nodeid] = report.outcome


class InvariantStage:
    """Runs the suite with pytest and writes a report only when every test passed."""

    def __init__(self, suite: Path, report: Path) -> None:
        """Run the test file `suite`; write the report to `report`."""
        self._suite = suite
        self._report = report

    def run(self) -> InvariantReport:
        """Run the suite and write the report.

        Raises:
            SplitInvariantError: A test failed or was skipped, or the suite ran no test. No
                report is written then, so a stage that depends on it does not run.
        """
        # D28: the suite runs under pytest, a dev-group package the other stages do not need
        import pytest  # noqa: PLC0415

        recorder = OutcomeRecorder()
        exit_code = pytest.main([str(self._suite), *PYTEST_ARGUMENTS], plugins=[recorder])
        not_passed = sorted(
            name for name, outcome in recorder.outcomes.items() if outcome != "passed"
        )
        if exit_code != pytest.ExitCode.OK or not_passed or not recorder.outcomes:
            message = (
                f"{self._suite}: pytest exit code {int(exit_code)}, {len(recorder.outcomes)} "
                f"test(s) run, not passed: {', '.join(not_passed) or 'none'}"
            )
            raise SplitInvariantError(message)
        report = InvariantReport(passed=tuple(sorted(recorder.outcomes)))
        self._write(report)
        logger.info("split invariants hold: %d test(s) passed", len(report.passed))
        return report

    def _write(self, report: InvariantReport) -> None:
        self._report.parent.mkdir(parents=True, exist_ok=True)
        with atomic_destination(self._report) as temporary:
            temporary.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
