from pathlib import Path

import polars as pl
import pytest

from banhammer.labeling import CommandClass, CommandFlagsError, CommandStore, CommandTextsError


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


def texts_frame(ids: list[str | None], texts: list[str | None]) -> pl.DataFrame:
    return pl.DataFrame(
        {"message_id": ids, "text": texts, "invocation": [".t"] * len(ids)},
        schema={"message_id": pl.String, "text": pl.String, "invocation": pl.String},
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


def test_the_texts_are_written_and_read_back(tmp_path: Path) -> None:
    store = CommandStore(tmp_path)
    texts = texts_frame(["a", "b"], ["one", "two"])
    store.write_texts(texts)
    assert store.read_texts().equals(texts)


def test_a_texts_file_with_another_schema_is_an_error(tmp_path: Path) -> None:
    store = CommandStore(tmp_path)
    pl.DataFrame({"message_id": ["a"]}).write_parquet(tmp_path / "command_texts.parquet")
    with pytest.raises(CommandTextsError, match="are not the texts"):
        store.read_texts()


def test_a_message_listed_twice_in_the_texts_is_an_error(tmp_path: Path) -> None:
    store = CommandStore(tmp_path)
    store.write_texts(texts_frame(["a", "a"], ["one", "two"]))
    with pytest.raises(CommandTextsError, match="1 repeated message id"):
        store.read_texts()


@pytest.mark.parametrize(
    ("ids", "texts", "expected"),
    [
        (["id-a", None], ["text-one", "text-two"], "1 null message id"),
        (["id-a", "id-b"], ["text-one", None], "1 null text"),
        (["id-a", "id-b"], ["text-one", ""], "1 empty text"),
        (["id-a", "id-b"], ["  ", ""], "2 empty text"),
    ],
)
def test_a_null_id_a_null_text_or_an_empty_text_is_an_error_with_counts_only(
    tmp_path: Path, ids: list[str | None], texts: list[str | None], expected: str
) -> None:
    store = CommandStore(tmp_path)
    store.write_texts(texts_frame(ids, texts))
    with pytest.raises(CommandTextsError, match=expected) as raised:
        store.read_texts()
    assert not [value for value in [*ids, *texts] if value and value in str(raised.value)]
