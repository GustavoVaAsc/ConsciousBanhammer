import hashlib
from pathlib import Path

import pytest

from banhammer.models.constants import EXAMPLES_FILE_NAME, RULESETS_FILE_NAME
from banhammer.models.errors import TrainingDataError
from banhammer.models.training_records import TrainingData
from banhammer.models.training_store import TrainingDataStore
from models_training import example, ruleset

SECRET = "never-in-an-error"  # noqa: S105


def small_data() -> TrainingData:
    return TrainingData(rulesets=(ruleset("r1"),), examples=(example("r1-a", "r1"),))


def test_the_store_writes_one_line_per_record_in_two_named_files(tmp_path: Path) -> None:
    TrainingDataStore().write(small_data(), tmp_path)
    assert len((tmp_path / EXAMPLES_FILE_NAME).read_text(encoding="utf-8").splitlines()) == 1
    assert len((tmp_path / RULESETS_FILE_NAME).read_text(encoding="utf-8").splitlines()) == 1


def test_reading_returns_what_was_written(tmp_path: Path) -> None:
    store = TrainingDataStore()
    store.write(small_data(), tmp_path)
    assert store.read(tmp_path) == small_data()


def test_a_missing_file_is_a_training_data_error(tmp_path: Path) -> None:
    with pytest.raises(TrainingDataError, match=RULESETS_FILE_NAME):
        TrainingDataStore().read(tmp_path)


def test_a_malformed_line_is_reported_by_number_and_never_quoted(tmp_path: Path) -> None:
    store = TrainingDataStore()
    store.write(small_data(), tmp_path)
    path = tmp_path / EXAMPLES_FILE_NAME
    path.write_text(path.read_text(encoding="utf-8") + f'{{"pair_id": "{SECRET}"}}\n', "utf-8")
    with pytest.raises(TrainingDataError, match="line 2") as error:
        store.read(tmp_path)
    assert SECRET not in str(error.value)


def test_a_line_that_is_not_json_is_reported_without_its_text(tmp_path: Path) -> None:
    store = TrainingDataStore()
    store.write(small_data(), tmp_path)
    (tmp_path / RULESETS_FILE_NAME).write_text(f"{SECRET}\n", encoding="utf-8")
    with pytest.raises(TrainingDataError, match="line 1") as error:
        store.read(tmp_path)
    assert SECRET not in str(error.value)


def test_records_that_contradict_each_other_are_rejected_with_the_reason(tmp_path: Path) -> None:
    store = TrainingDataStore()
    store.write(small_data(), tmp_path)
    other = TrainingData(rulesets=(ruleset("r2"),), examples=(example("r2-a", "r2"),))
    store.write(other, tmp_path / "other")
    (tmp_path / RULESETS_FILE_NAME).write_text(
        (tmp_path / "other" / RULESETS_FILE_NAME).read_text(encoding="utf-8"), encoding="utf-8"
    )
    with pytest.raises(TrainingDataError, match="unknown ruleset"):
        store.read(tmp_path)


def test_blank_lines_are_ignored(tmp_path: Path) -> None:
    store = TrainingDataStore()
    store.write(small_data(), tmp_path)
    path = tmp_path / EXAMPLES_FILE_NAME
    path.write_text("\n" + path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert store.read(tmp_path) == small_data()


def test_the_digest_is_of_the_bytes_the_data_was_read_from(tmp_path: Path) -> None:
    store = TrainingDataStore()
    store.write(small_data(), tmp_path)
    data, first = store.read_with_digest(tmp_path)
    assert data == small_data()
    assert store.read_with_digest(tmp_path)[1] == first
    assert len(first.examples_sha256) == len(first.rulesets_sha256) == 64
    raw = (tmp_path / EXAMPLES_FILE_NAME).read_bytes()
    assert first.examples_sha256 == hashlib.sha256(raw).hexdigest()
    with (tmp_path / EXAMPLES_FILE_NAME).open("a", encoding="utf-8") as stream:
        stream.write("\n")
    changed = store.read_with_digest(tmp_path)[1]
    assert changed.examples_sha256 != first.examples_sha256
    assert changed.rulesets_sha256 == first.rulesets_sha256


def test_the_digest_of_a_missing_file_is_a_training_data_error(tmp_path: Path) -> None:
    with pytest.raises(TrainingDataError, match="cannot be read"):
        TrainingDataStore().read_with_digest(tmp_path)
