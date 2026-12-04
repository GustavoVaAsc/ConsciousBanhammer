from contextlib import closing
from pathlib import Path

import pytest

from banhammer.labeling import (
    STEPB_CALLS_FILE_NAME,
    CachedCall,
    CallOutcome,
    LedgerExistsError,
    LedgerMissingError,
    open_ledger,
)


def spend(path: Path, cost: float) -> None:
    with closing(open_ledger(path, start_new_ledger=True)) as ledger:
        ledger.put(
            CachedCall(
                content="{}",
                prompt_tokens=10,
                completion_tokens=2,
                cost=cost,
                seconds=0.1,
                outcome=CallOutcome.ANSWERED,
                key="k",
                model="m",
                revision="r",
                prompt_version="v1",
            )
        )


def test_a_new_ledger_is_started_only_when_the_owner_says_so(tmp_path: Path) -> None:
    path = tmp_path / "cache" / STEPB_CALLS_FILE_NAME
    with closing(open_ledger(path, start_new_ledger=True)) as ledger:
        assert ledger.total_cost() == 0
    assert path.exists()


def test_a_missing_ledger_stops_the_run_because_a_new_one_restarts_the_cap_at_zero(
    tmp_path: Path,
) -> None:
    path = tmp_path / "cache" / STEPB_CALLS_FILE_NAME
    with pytest.raises(LedgerMissingError, match="start_new_ledger") as error:
        open_ledger(path, start_new_ledger=False)
    assert str(path) in str(error.value)
    assert not path.parent.exists()
    path.parent.mkdir()
    with pytest.raises(LedgerMissingError):
        open_ledger(path, start_new_ledger=False)
    assert not path.exists()


def test_a_ledger_that_records_spending_keeps_its_total_when_reopened(tmp_path: Path) -> None:
    path = tmp_path / STEPB_CALLS_FILE_NAME
    spend(path, 2.5)
    with closing(open_ledger(path, start_new_ledger=False)) as ledger:
        assert ledger.total_cost() == 2.5
    with pytest.raises(LedgerExistsError, match="start_new_ledger"):
        open_ledger(path, start_new_ledger=True)
    with closing(open_ledger(path, start_new_ledger=False)) as ledger:
        assert ledger.total_cost() == 2.5


def test_the_switch_works_once_an_existing_empty_ledger_is_refused_too(tmp_path: Path) -> None:
    path = tmp_path / STEPB_CALLS_FILE_NAME
    open_ledger(path, start_new_ledger=True).close()
    with pytest.raises(LedgerExistsError, match="false"):
        open_ledger(path, start_new_ledger=True)


def test_a_dangling_link_in_the_place_of_the_ledger_is_not_taken_for_a_new_ledger(
    tmp_path: Path,
) -> None:
    path = tmp_path / STEPB_CALLS_FILE_NAME
    path.symlink_to(tmp_path / "gone.jsonl")
    with pytest.raises(LedgerExistsError):
        open_ledger(path, start_new_ledger=True)
