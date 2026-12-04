import json
from pathlib import Path

import pytest

from annotation_items import make_label
from banhammer.annotation import LabelLog, LabelWriteError, OutputPathError
from banhammer.core.records import HumanLabelReader


def test_records_are_appended_one_line_each_and_read_back(tmp_path: Path) -> None:
    log = LabelLog(tmp_path / "out" / "labels.jsonl", tmp_path / "items.jsonl")
    first, second = make_label("a"), make_label("b", minutes=1)
    log.append(first)
    log.append(second)
    assert len(log.path.read_text(encoding="utf-8").splitlines()) == 2
    assert HumanLabelReader().read_all(log.path) == (first, second)


def test_existing_lines_are_never_rewritten(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    LabelLog(path, tmp_path / "items.jsonl").append(make_label("a"))
    before = path.read_bytes()
    LabelLog(path, tmp_path / "items.jsonl").append(make_label("a", severity=2, minutes=1))
    assert path.read_bytes().startswith(before)


def test_a_line_holds_the_agreed_keys_only(tmp_path: Path) -> None:
    log = LabelLog(tmp_path / "labels.jsonl", tmp_path / "items.jsonl")
    log.append(make_label("a"))
    keys = set(json.loads(log.path.read_text(encoding="utf-8")))
    assert keys == {
        "pair_id",
        "verdict",
        "severity",
        "rule_ids",
        "discretion_used",
        "skipped",
        "labelled_at",
        "annotator",
    }


def test_a_file_that_does_not_end_in_a_newline_never_gets_a_glued_record(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    path.write_bytes(make_label("a").model_dump_json().encode())
    LabelLog(path, tmp_path / "items.jsonl").append(make_label("b", minutes=1))
    assert [label.pair_id for label in HumanLabelReader().read_all(path)] == ["a", "b"]


def test_the_label_file_may_not_be_the_item_file(tmp_path: Path) -> None:
    path = tmp_path / "items.jsonl"
    path.write_text("", encoding="utf-8")
    with pytest.raises(OutputPathError, match="item file"):
        LabelLog(path, tmp_path / "." / "items.jsonl")


def test_the_label_file_may_not_be_the_item_file_through_a_hard_link(tmp_path: Path) -> None:
    items = tmp_path / "items.jsonl"
    items.write_text("", encoding="utf-8")
    alias = tmp_path / "alias.jsonl"
    alias.hardlink_to(items)
    with pytest.raises(OutputPathError, match="item file"):
        LabelLog(alias, items)


def test_the_label_file_may_not_be_a_symbolic_link(tmp_path: Path) -> None:
    target = tmp_path / "elsewhere.jsonl"
    target.write_text("", encoding="utf-8")
    link = tmp_path / "labels.jsonl"
    link.symlink_to(target)
    with pytest.raises(OutputPathError, match="symbolic link"):
        LabelLog(link, tmp_path / "items.jsonl")


def test_a_file_swapped_for_a_symbolic_link_after_the_check_is_not_followed(
    tmp_path: Path,
) -> None:
    path = tmp_path / "labels.jsonl"
    log = LabelLog(path, tmp_path / "items.jsonl")
    target = tmp_path / "elsewhere.jsonl"
    path.symlink_to(target)
    with pytest.raises(LabelWriteError):
        log.append(make_label("a"))
    assert not target.exists()


def test_a_failed_write_is_a_label_write_error_without_a_path_leak(tmp_path: Path) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("", encoding="utf-8")
    log = LabelLog(blocker / "labels.jsonl", tmp_path / "items.jsonl")
    with pytest.raises(LabelWriteError, match="nothing saved"):
        log.append(make_label("a"))
