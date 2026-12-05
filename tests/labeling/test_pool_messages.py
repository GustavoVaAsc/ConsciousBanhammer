from pathlib import Path

import polars as pl
import pytest

from banhammer.labeling import CommandStore, PoolMessages, Stage1InputError
from banhammer.messages import MessageStore


def texts(rows: dict[str, tuple[str, str]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "message_id": list(rows),
            "text": [text for text, _ in rows.values()],
            "invocation": [invocation for _, invocation in rows.values()],
        },
        schema={"message_id": pl.String, "text": pl.String, "invocation": pl.String},
    )


def pool_of(tmp_path: Path, frozen: pl.DataFrame, mined: pl.DataFrame) -> PoolMessages:
    pool = tmp_path / "pool"
    pool.mkdir()
    pl.DataFrame(
        {
            "message_id": ["f1", "f2", "m1", "m2", "x1"],
            "text": [".t <frozen one>", "<frozen two>", "!np <mined one>", "<mined two>", "<ext>"],
        }
    ).write_parquet(pool / "messages.parquet")
    CommandStore(tmp_path / "frozen").write_texts(frozen)
    CommandStore(tmp_path / "mined").write_texts(mined)
    return PoolMessages(
        MessageStore(pool), CommandStore(tmp_path / "frozen"), CommandStore(tmp_path / "mined")
    )


def test_the_kept_commands_of_the_frozen_and_the_mined_files_are_both_cut_to_their_text(
    tmp_path: Path,
) -> None:
    frozen = texts({"f1": ("<frozen one>", ".t")})
    mined = texts({"m1": ("<mined one>", "!np")})
    result = pool_of(tmp_path, frozen, mined).read()
    assert result["message_id"].to_list() == ["f1", "f2", "m1", "m2", "x1"]
    assert result["text"].to_list() == [
        "<frozen one>",
        "<frozen two>",
        "<mined one>",
        "<mined two>",
        "<ext>",
    ]
    assert result["invocation"].to_list() == [".t", None, "!np", None, None]


def test_a_mined_text_of_a_message_the_pool_dropped_is_left_out(tmp_path: Path) -> None:
    frozen = texts({"f1": ("<frozen one>", ".t")})
    mined = texts({"m1": ("<mined one>", "!np"), "dropped": ("<gone>", "!x")})
    result = pool_of(tmp_path, frozen, mined).read()
    assert "dropped" not in result["message_id"].to_list()
    assert result["text"].to_list()[2] == "<mined one>"


def test_a_frozen_text_of_a_message_the_pool_lacks_is_an_error_that_counts_and_never_quotes(
    tmp_path: Path,
) -> None:
    frozen = texts({"f1": ("<frozen one>", ".t"), "lost": ("<lost>", ".t")})
    with pytest.raises(Stage1InputError, match=r"^1 stripped text\(s\) name a message") as raised:
        pool_of(tmp_path, frozen, texts({})).read()
    assert "lost" not in str(raised.value)


def test_a_message_with_a_text_in_both_files_is_an_error_that_counts(tmp_path: Path) -> None:
    both = texts({"m1": ("<mined one>", "!np")})
    with pytest.raises(Stage1InputError, match=r"^1 message\(s\) have a stripped text in both"):
        pool_of(tmp_path, both, both).read()


def test_a_pool_without_any_kept_command_is_read_as_it_is(tmp_path: Path) -> None:
    result = pool_of(tmp_path, texts({}), texts({})).read()
    assert result["text"].to_list()[0] == ".t <frozen one>"
    assert result["invocation"].null_count() == result.height


def test_only_the_asked_messages_are_read_with_their_stripped_texts(tmp_path: Path) -> None:
    frozen = texts({"f1": ("<frozen one>", ".t")})
    mined = texts({"m1": ("<mined one>", "!np")})
    result = pool_of(tmp_path, frozen, mined).read({"f1", "m2"})
    assert result["message_id"].to_list() == ["f1", "m2"]
    assert result["text"].to_list() == ["<frozen one>", "<mined two>"]
    assert result["invocation"].to_list() == [".t", None]


def test_asking_for_no_message_reads_none(tmp_path: Path) -> None:
    frozen = texts({"f1": ("<frozen one>", ".t")})
    result = pool_of(tmp_path, frozen, texts({})).read(set())
    assert result.height == 0
