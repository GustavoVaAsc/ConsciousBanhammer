import os
from pathlib import Path

import pytest

from banhammer.pairing import InvariantReport, InvariantStage, SplitInvariantError

PASSING = (
    "def test_holds() -> None:\n    assert True\n\n\n"
    "def test_also_holds() -> None:\n    assert 1 + 1 == 2\n"
)
FAILING = (
    "def test_holds() -> None:\n    assert True\n\n\ndef test_breaks() -> None:\n    assert False\n"
)
SKIPPING = "import pytest\n\n\ndef test_skips() -> None:\n    pytest.skip('no artifacts')\n"
EMPTY = "VALUE = 1\n"


def suite(tmp_path: Path, source: str) -> Path:
    path = tmp_path / "suite" / "test_suite.py"
    path.parent.mkdir()
    path.write_text(source, encoding="utf-8")
    return path


def test_a_passing_suite_writes_the_report(tmp_path: Path) -> None:
    report = tmp_path / "out" / "report.json"
    result = InvariantStage(suite(tmp_path, PASSING), report).run()
    assert [name.split("::")[1] for name in result.passed] == ["test_also_holds", "test_holds"]
    assert InvariantReport.model_validate_json(report.read_text(encoding="utf-8")) == result


@pytest.mark.parametrize("source", [FAILING, SKIPPING, EMPTY])
def test_a_failing_skipping_or_empty_suite_raises_and_writes_nothing(
    tmp_path: Path, source: str
) -> None:
    report = tmp_path / "report.json"
    with pytest.raises(SplitInvariantError):
        InvariantStage(suite(tmp_path, source), report).run()
    assert not report.exists()


def test_a_missing_suite_raises(tmp_path: Path) -> None:
    with pytest.raises(SplitInvariantError):
        InvariantStage(tmp_path / "absent.py", tmp_path / "report.json").run()


def test_the_suite_runs_in_this_process_although_its_configuration_asks_for_workers(
    tmp_path: Path,
) -> None:
    source = (
        f"import os\n\n\ndef test_runs_here() -> None:\n    assert os.getpid() == {os.getpid()}\n"
    )
    path = suite(tmp_path, source).rename(tmp_path / "suite" / "test_in_process_suite.py")
    (path.parent / "pytest.ini").write_text(
        "[pytest]\naddopts = -n 2 --import-mode=importlib\n", encoding="utf-8"
    )
    result = InvariantStage(path, tmp_path / "report.json").run()
    assert len(result.passed) == 1
