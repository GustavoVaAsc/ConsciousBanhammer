from pathlib import Path

import gradio as gr
import pytest

from annotation_items import START, make_item
from banhammer.annotation import (
    AnnotationSession,
    ItemQueue,
    LabelBuilder,
    LabelLog,
)
from banhammer.annotation.constants import ACTION_ID, FINISHED_TEXT, KEPT_TEXT
from banhammer.annotation.gradio_view import LabelPage
from banhammer.core.records import HumanLabelReader

RULE_NUMBERS = (1, 2, 3, 4)
STATUS = -2
SHOWN = -1
INVOCATION = 4
VERDICT = 5
PRIMARY = 7
OTHERS = 8


def open_page(tmp_path: Path, rules_per_item: int = 2, label_path: Path | None = None) -> LabelPage:
    items = [
        make_item(pair_id, rules=rules_per_item, invocation="!rep" if pair_id == "a" else None)
        for pair_id in ("a", "b", "c")
    ]
    log = LabelLog(label_path or tmp_path / "labels.jsonl", tmp_path / "items.jsonl")
    session = AnnotationSession(
        ItemQueue(items, {}), LabelBuilder("annotator-a", lambda: START), log
    )
    return LabelPage(session, RULE_NUMBERS)


def save(page: LabelPage, shown_id: str, **fields: object) -> tuple[object, ...]:
    values = {
        "verdict": "V1",
        "severity": 1,
        "primary": 1,
        "others": [],
        "discretion": False,
        "cannot_judge": False,
        **fields,
    }
    return page._save(*values.values(), shown_id)


def labels(tmp_path: Path) -> dict:
    return HumanLabelReader().read_resolved(tmp_path / "labels.jsonl")


def test_the_page_builds_with_private_events_and_the_rule_numbers_it_was_given(
    tmp_path: Path,
) -> None:
    page = open_page(tmp_path)
    config = page._page.get_config_file()
    assert config["dependencies"]
    assert all(dependency["api_visibility"] == "private" for dependency in config["dependencies"])
    dropdown = next(c for c in config["components"] if c["props"].get("label") == "Primary rule")
    assert [value for _, value in dropdown["props"]["choices"]] == list(RULE_NUMBERS)


def test_the_first_screen_shows_the_first_item_and_its_id(tmp_path: Path) -> None:
    screen = open_page(tmp_path)._show()
    assert screen[SHOWN] == "a"
    assert screen[1].startswith("1. [rs-1]")
    assert screen[3] == "placeholder message of a"
    assert screen[0] == "0 of 3 items have a record."


def test_a_valid_save_writes_the_record_and_shows_the_next_item(tmp_path: Path) -> None:
    page = open_page(tmp_path)
    screen = save(page, "a", others=[2])
    assert screen[SHOWN] == "b"
    assert labels(tmp_path)["a"].rule_ids == ("rs-1", "rs-2")


def test_an_invalid_save_keeps_every_field_and_shows_the_message(tmp_path: Path) -> None:
    page = open_page(tmp_path)
    screen = save(page, "a", severity=3)
    assert "V1 admits severity [1, 2]" in screen[STATUS]
    assert len(screen) == 13
    assert [type(cell) for cell in screen[:STATUS]] == [dict] * 11
    assert screen[SHOWN] == {"__type__": "update"}
    assert not (tmp_path / "labels.jsonl").exists()


def test_a_stale_save_reloads_the_screen_with_a_notice_and_writes_nothing(tmp_path: Path) -> None:
    page = open_page(tmp_path)
    save(page, "a")
    screen = save(page, "a")
    assert "out of date" in screen[STATUS]
    assert screen[SHOWN] == "b"
    assert list(labels(tmp_path)) == ["a"]


def test_a_failed_write_shows_a_message_and_the_item_stays(tmp_path: Path) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("", encoding="utf-8")
    page = open_page(tmp_path, label_path=blocker / "labels.jsonl")
    screen = save(page, "a")
    assert "nothing saved" in screen[STATUS]
    assert page._show()[SHOWN] == "a"


def test_a_rule_number_above_the_items_own_count_is_refused_with_the_item_range(
    tmp_path: Path,
) -> None:
    page = open_page(tmp_path, rules_per_item=2)
    screen = save(page, "a", primary=4)
    assert "1 to 2" in screen[STATUS]
    assert not (tmp_path / "labels.jsonl").exists()


@pytest.mark.parametrize(
    ("verdict", "expected"),
    [(None, [0, 1, 2, 3]), ("V0", [0]), ("V1", [1, 2]), ("V2", [1, 2, 3]), ("V3", [1, 2, 3])],
)
def test_the_severity_choices_follow_the_valid_grid(
    tmp_path: Path, verdict: str | None, expected: list[int]
) -> None:
    radio = open_page(tmp_path)._severity_choices(verdict)
    assert isinstance(radio, gr.Radio)
    assert [value for _, value in radio.choices] == expected


def test_a_change_to_v0_clears_the_rules(tmp_path: Path) -> None:
    _, primary, others = open_page(tmp_path)._verdict_changed("V0")
    assert isinstance(primary, gr.Dropdown)
    assert primary.value is None
    assert isinstance(others, gr.CheckboxGroup)
    assert others.value == []


@pytest.mark.parametrize("verdict", ["V1", "V2", "V3", None])
def test_any_other_verdict_leaves_the_rules_alone(tmp_path: Path, verdict: str | None) -> None:
    _, primary, others = open_page(tmp_path)._verdict_changed(verdict)
    assert primary == gr.skip()
    assert others == gr.skip()


def test_the_verdict_change_updates_the_severity_and_both_rule_inputs(tmp_path: Path) -> None:
    config = open_page(tmp_path)._page.get_config_file()
    outputs = [
        len(dependency["outputs"])
        for dependency in config["dependencies"]
        if dependency["targets"] and dependency["targets"][0][1] == "input"
    ]
    assert outputs == [3]


def test_back_reopens_the_last_item_with_its_record_and_keep_moves_on(tmp_path: Path) -> None:
    page = open_page(tmp_path)
    save(page, "a", others=[2])
    screen = page._back("b")
    assert screen[SHOWN] == "a"
    assert screen[VERDICT] == "V1"
    assert screen[PRIMARY] == 1
    assert screen[OTHERS] == [2]
    kept = page._keep("a")
    assert kept[SHOWN] == "b"
    assert kept[STATUS] == KEPT_TEXT
    assert len((tmp_path / "labels.jsonl").read_text(encoding="utf-8").splitlines()) == 1


def test_keep_at_the_frontier_leaves_the_status_unchanged(tmp_path: Path) -> None:
    page = open_page(tmp_path)
    save(page, "a")
    screen = page._keep("b")
    assert screen[STATUS] == ""
    assert screen[SHOWN] == "b"


def test_the_stale_notice_is_shown_on_the_finished_screen_too(tmp_path: Path) -> None:
    page = open_page(tmp_path)
    for pair_id in ("a", "b", "c"):
        save(page, pair_id)
    screen = page._back("a")
    assert "out of date" in screen[STATUS]
    assert FINISHED_TEXT in screen[STATUS]
    assert screen[SHOWN] == ""


def test_the_three_actions_share_one_concurrency_id(tmp_path: Path) -> None:
    functions = open_page(tmp_path)._page.fns.values()
    actions = [fn for fn in functions if fn.name in {"_save", "_back", "_keep"}]
    assert len(actions) == 3
    assert {fn.concurrency_id for fn in actions} == {ACTION_ID}
    assert {fn.concurrency_limit for fn in actions} == {1}


def test_a_stale_back_reloads_instead_of_moving(tmp_path: Path) -> None:
    page = open_page(tmp_path)
    save(page, "a")
    screen = page._back("zzz")
    assert "out of date" in screen[STATUS]
    assert screen[SHOWN] == "b"


def test_the_finished_screen_has_no_item_and_back_works_from_it(tmp_path: Path) -> None:
    page = open_page(tmp_path)
    for pair_id in ("a", "b", "c"):
        screen = save(page, pair_id)
    assert screen[STATUS] == FINISHED_TEXT
    assert screen[SHOWN] == ""
    assert page._back("")[SHOWN] == "c"


def test_cannot_judge_saves_a_label_free_record(tmp_path: Path) -> None:
    page = open_page(tmp_path)
    save(page, "a", verdict=None, severity=None, primary=None, others=[], cannot_judge=True)
    assert labels(tmp_path)["a"].skipped


def test_the_bot_command_line_shows_for_a_cut_message_and_is_hidden_for_the_others(
    tmp_path: Path,
) -> None:
    page = open_page(tmp_path)
    cut = page._show()[INVOCATION]
    assert (cut.value, cut.visible) == ("Bot command removed: !rep", True)
    plain = save(page, "a")[INVOCATION]
    assert (plain.value, plain.visible) == ("", False)
    finished = page._show()
    assert not finished[INVOCATION].visible


def test_the_bot_command_line_sits_in_a_plain_textbox_never_markup(tmp_path: Path) -> None:
    config = open_page(tmp_path)._page.get_config_file()
    boxes = [c for c in config["components"] if c["type"] == "textbox"]
    assert len(boxes) == 4
    assert not any(
        c["type"] == "markdown" and "removed" in str(c["props"]) for c in config["components"]
    )
