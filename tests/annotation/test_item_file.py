from pathlib import Path

import pytest

from annotation_items import make_item, make_rule
from banhammer.annotation import ItemFileError, read_items


def write_items(path: Path, *pair_ids: str) -> None:
    path.write_text(
        "".join(make_item(pair_id).model_dump_json() + "\n" for pair_id in pair_ids),
        encoding="utf-8",
    )


def test_items_are_read_in_file_order_and_blank_lines_are_skipped(tmp_path: Path) -> None:
    path = tmp_path / "items.jsonl"
    write_items(path, "b", "a")
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert [item.pair_id for item in read_items(path)] == ["b", "a"]


def test_a_missing_file_is_an_item_file_error(tmp_path: Path) -> None:
    with pytest.raises(ItemFileError, match="cannot be read"):
        read_items(tmp_path / "absent.jsonl")


def test_an_empty_file_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "items.jsonl"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ItemFileError, match="no items"):
        read_items(path)


def test_a_repeated_pair_id_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "items.jsonl"
    write_items(path, "a", "a")
    with pytest.raises(ItemFileError, match="repeat"):
        read_items(path)


def test_an_item_that_repeats_a_rule_id_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "items.jsonl"
    item = make_item("a").model_copy(update={"rules": (make_rule(1), make_rule(1))})
    path.write_text(item.model_dump_json() + "\n", encoding="utf-8")
    with pytest.raises(ItemFileError, match="1 items repeat a rule id"):
        read_items(path)


def test_a_bad_line_is_named_by_number_and_never_quoted(tmp_path: Path) -> None:
    path = tmp_path / "items.jsonl"
    path.write_text(
        make_item("a").model_dump_json() + '\n{"message": "SECRET-TEXT"}\n', encoding="utf-8"
    )
    with pytest.raises(ItemFileError, match="line 2") as caught:
        read_items(path)
    assert "SECRET-TEXT" not in str(caught.value)


def test_a_line_that_is_not_utf8_is_a_subpackage_error_with_its_number(tmp_path: Path) -> None:
    path = tmp_path / "items.jsonl"
    path.write_bytes(make_item("a").model_dump_json().encode() + b"\n\xff\xfe\n")
    with pytest.raises(ItemFileError, match="line 2 is not valid UTF-8"):
        read_items(path)
