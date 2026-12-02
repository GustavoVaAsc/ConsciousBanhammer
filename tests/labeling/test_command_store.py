from pathlib import Path

import polars as pl
import pytest

from banhammer.labeling import CommandClass, CommandFlagsError, CommandStore


def write(store: CommandStore, ids: list[str | None], classes: list[str | None]) -> None:
    store.write_flags(
        pl.DataFrame(
            {
                "message_id": ids,
                "is_candidate": [True] * len(ids),
                "command_class": classes,
                "answer_source": ["judge"] * len(ids),
            }
        )
    )


def test_the_classes_are_read_by_message_id_and_null_stays_unknown(tmp_path: Path) -> None:
    store = CommandStore(tmp_path)
    write(
        store, ["a", "b", "c", "d"], ["command_only", "command_with_content", "not_command", None]
    )
    assert store.read_classes() == {
        "a": CommandClass.COMMAND_ONLY,
        "b": CommandClass.COMMAND_WITH_CONTENT,
        "c": CommandClass.NOT_COMMAND,
        "d": None,
    }


def test_a_class_that_is_not_known_is_an_error_without_message_text(tmp_path: Path) -> None:
    store = CommandStore(tmp_path)
    write(store, ["a"], ["command_maybe"])
    with pytest.raises(CommandFlagsError, match="not a known one"):
        store.read_classes()


def test_a_repeated_message_id_is_an_error(tmp_path: Path) -> None:
    store = CommandStore(tmp_path)
    write(store, ["a", "a"], ["command_only", "not_command"])
    with pytest.raises(CommandFlagsError, match="1 repeated message id"):
        store.read_classes()


def test_a_null_message_id_is_an_error(tmp_path: Path) -> None:
    store = CommandStore(tmp_path)
    write(store, ["a", None], ["command_only", "not_command"])
    with pytest.raises(CommandFlagsError, match="1 null message id"):
        store.read_classes()


def test_a_file_that_is_not_the_flags_schema_is_an_error(tmp_path: Path) -> None:
    store = CommandStore(tmp_path)
    pl.DataFrame({"message_id": ["a"], "command_class": ["command_only"]}).write_parquet(
        tmp_path / "command_flags.parquet"
    )
    with pytest.raises(CommandFlagsError, match="are not the flags"):
        store.read_classes()
