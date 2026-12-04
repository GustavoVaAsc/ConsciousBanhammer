import threading
from pathlib import Path

import pytest

from annotation_items import START, make_item, pass_form, violation_form
from banhammer.annotation import (
    AnnotationSession,
    InvalidLabelFormError,
    ItemQueue,
    LabelBuilder,
    LabelForm,
    LabelLog,
    LabelWriteError,
    StaleItemError,
)
from banhammer.core.records import HumanLabelReader, HumanVerdictLabel


def open_session(tmp_path: Path, label_path: Path | None = None) -> AnnotationSession:
    items = [make_item(pair_id) for pair_id in ("a", "b", "c")]
    log = LabelLog(label_path or tmp_path / "labels.jsonl", tmp_path / "items.jsonl")
    resolved = HumanLabelReader().read_resolved(log.path)
    return AnnotationSession(
        ItemQueue(items, resolved), LabelBuilder("annotator-a", lambda: START), log
    )


def saved(tmp_path: Path) -> dict:
    return HumanLabelReader().read_resolved(tmp_path / "labels.jsonl")


def shown(session: AnnotationSession) -> str:
    return "" if session.view is None else session.view.pair_id


def cannot_judge() -> LabelForm:
    return LabelForm(
        verdict=None,
        severity=None,
        primary_rule=None,
        other_rules=(),
        discretion_used=False,
        cannot_judge=True,
    )


def test_saving_writes_a_record_and_shows_the_next_item(tmp_path: Path) -> None:
    session = open_session(tmp_path)
    assert shown(session) == "a"
    session.submit(violation_form(), "a")
    assert shown(session) == "b"
    assert session.progress == (1, 3)
    assert list(saved(tmp_path)) == ["a"]


def test_an_invalid_form_writes_nothing_and_keeps_the_item(tmp_path: Path) -> None:
    session = open_session(tmp_path)
    with pytest.raises(InvalidLabelFormError):
        session.submit(violation_form(severity=3), "a")
    assert not (tmp_path / "labels.jsonl").exists()
    assert shown(session) == "a"


def test_a_save_for_another_item_than_the_current_one_is_refused_and_writes_nothing(
    tmp_path: Path,
) -> None:
    session = open_session(tmp_path)
    session.submit(violation_form(), "a")
    before = (tmp_path / "labels.jsonl").read_bytes()
    with pytest.raises(StaleItemError, match="out of date"):
        session.submit(violation_form(), "a")
    assert (tmp_path / "labels.jsonl").read_bytes() == before
    assert shown(session) == "b"


def test_going_back_and_keeping_are_bound_to_the_shown_item_too(tmp_path: Path) -> None:
    session = open_session(tmp_path)
    session.submit(violation_form(), "a")
    with pytest.raises(StaleItemError):
        session.go_back("zzz")
    with pytest.raises(StaleItemError):
        session.keep_as_is("a")
    assert shown(session) == "b"


def test_a_failed_write_does_not_advance_the_walk(tmp_path: Path) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("", encoding="utf-8")
    session = open_session(tmp_path, blocker / "labels.jsonl")
    with pytest.raises(LabelWriteError):
        session.submit(violation_form(), "a")
    assert shown(session) == "a"
    assert session.progress == (0, 3)


def test_a_restarted_session_resumes_after_the_labelled_items(tmp_path: Path) -> None:
    first = open_session(tmp_path)
    first.submit(violation_form(), "a")
    first.submit(pass_form(), "b")
    second = open_session(tmp_path)
    assert shown(second) == "c"
    assert second.progress == (2, 3)


def test_a_correction_appends_a_record_that_supersedes_the_old_one(tmp_path: Path) -> None:
    session = open_session(tmp_path)
    session.submit(violation_form(severity=1), "a")
    session.submit(pass_form(), "b")
    session.go_back("c")
    assert shown(session) == "b"
    assert session.view is not None
    assert session.view.prefill is not None
    assert session.view.prefill.verdict == "V0"
    session.submit(violation_form(severity=2, primary=2), "b")
    assert len((tmp_path / "labels.jsonl").read_text(encoding="utf-8").splitlines()) == 3
    resolved = saved(tmp_path)
    assert resolved["b"].severity == 2
    assert resolved["b"].rule_ids == ("rs-2",)
    assert resolved["a"].severity == 1
    assert shown(session) == "c"


def test_keep_as_is_leaves_the_file_untouched(tmp_path: Path) -> None:
    session = open_session(tmp_path)
    session.submit(violation_form(), "a")
    session.go_back("b")
    before = (tmp_path / "labels.jsonl").read_bytes()
    session.keep_as_is("a")
    assert (tmp_path / "labels.jsonl").read_bytes() == before
    assert shown(session) == "b"


def test_a_cannot_judge_item_can_be_reached_again_with_back_and_labelled(tmp_path: Path) -> None:
    session = open_session(tmp_path)
    session.submit(cannot_judge(), "a")
    session.submit(pass_form(), "b")
    session.go_back("c")
    session.go_back("b")
    assert shown(session) == "a"
    assert session.view is not None
    assert session.view.prefill is not None
    assert session.view.prefill.cannot_judge
    session.submit(violation_form(), "a")
    assert not saved(tmp_path)["a"].skipped


def test_finishing_every_item_leaves_no_view_and_back_still_works(tmp_path: Path) -> None:
    session = open_session(tmp_path)
    for pair_id in ("a", "b", "c"):
        session.submit(pass_form(), pair_id)
    assert session.view is None
    assert session.can_go_back
    session.go_back("")
    assert shown(session) == "c"


class BlockingLog(LabelLog):
    def __init__(self, path: Path, item_path: Path) -> None:
        super().__init__(path, item_path)
        self.inside = threading.Event()
        self.release = threading.Event()

    def append(self, label: HumanVerdictLabel) -> None:
        self.inside.set()
        assert self.release.wait(timeout=10)
        super().append(label)


def test_two_saves_of_the_same_item_never_interleave_and_only_one_is_written(
    tmp_path: Path,
) -> None:
    log = BlockingLog(tmp_path / "labels.jsonl", tmp_path / "items.jsonl")
    items = [make_item(pair_id) for pair_id in ("a", "b")]
    session = AnnotationSession(
        ItemQueue(items, {}), LabelBuilder("annotator-a", lambda: START), log
    )
    outcomes: list[str] = []

    def attempt() -> None:
        try:
            session.submit(violation_form(), "a")
            outcomes.append("saved")
        except StaleItemError:
            outcomes.append("stale")

    first = threading.Thread(target=attempt)
    second = threading.Thread(target=attempt)
    first.start()
    assert log.inside.wait(timeout=10)
    second.start()
    second.join(timeout=0.3)
    assert second.is_alive()
    log.release.set()
    first.join(timeout=10)
    second.join(timeout=10)
    assert sorted(outcomes) == ["saved", "stale"]
    assert len((tmp_path / "labels.jsonl").read_text(encoding="utf-8").splitlines()) == 1


def test_keep_as_is_says_whether_there_was_something_to_keep(tmp_path: Path) -> None:
    session = open_session(tmp_path)
    session.submit(violation_form(), "a")
    assert session.keep_as_is("b") is False
    session.go_back("b")
    assert session.keep_as_is("a") is True
