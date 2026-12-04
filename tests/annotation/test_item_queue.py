import pytest

from annotation_items import make_item, make_label
from banhammer.annotation import ItemQueue, LabelFileMismatchError


def items() -> list:
    return [make_item(pair_id) for pair_id in ("a", "b", "c", "d")]


def current_id(queue: ItemQueue) -> str | None:
    return None if queue.current is None else queue.current.pair_id


def labelled_queue(*pair_ids: str) -> ItemQueue:
    queue = ItemQueue(items(), {})
    for index, pair_id in enumerate(pair_ids):
        queue.record(make_label(pair_id, minutes=index))
    return queue


def test_a_fresh_queue_starts_at_the_first_item() -> None:
    queue = ItemQueue(items(), {})
    assert current_id(queue) == "a"
    assert (queue.labelled, queue.total) == (0, 4)
    assert not queue.can_go_back


def test_resume_skips_items_that_have_a_record_including_cannot_judge_ones() -> None:
    resolved = {
        "a": make_label("a"),
        "b": make_label("b", verdict=None, severity=None, rule_ids=()),
    }
    queue = ItemQueue(items(), resolved)
    assert current_id(queue) == "c"
    assert queue.labelled == 2


def test_resume_skips_a_labelled_item_in_the_middle() -> None:
    queue = ItemQueue(items(), {"b": make_label("b")})
    assert current_id(queue) == "a"
    queue.record(make_label("a", minutes=1))
    assert current_id(queue) == "c"


def test_recording_every_item_ends_the_queue() -> None:
    queue = labelled_queue("a", "b", "c", "d")
    assert queue.current is None
    assert queue.labelled == 4


def test_back_walks_several_steps_and_stops_at_the_first_labelled_item() -> None:
    queue = labelled_queue("a", "b", "c")
    queue.go_back()
    assert current_id(queue) == "c"
    queue.go_back()
    queue.go_back()
    assert current_id(queue) == "a"
    assert not queue.can_go_back
    queue.go_back()
    assert current_id(queue) == "a"


def test_a_reopened_item_shows_its_record_and_a_correction_moves_one_item_later() -> None:
    queue = labelled_queue("a", "b", "c")
    queue.go_back()
    queue.go_back()
    assert current_id(queue) == "b"
    assert queue.current_label == make_label("b", minutes=1)
    queue.record(make_label("b", severity=2, minutes=9))
    assert current_id(queue) == "c"
    assert queue.labelled == 3


def test_a_correction_does_not_reorder_the_history() -> None:
    queue = labelled_queue("a", "b", "c")
    queue.go_back()
    queue.go_back()
    queue.record(make_label("b", severity=2, minutes=9))
    queue.keep_as_is()
    assert current_id(queue) == "d"
    queue.go_back()
    assert current_id(queue) == "c"
    queue.go_back()
    assert current_id(queue) == "b"
    queue.go_back()
    assert current_id(queue) == "a"


def test_keep_as_is_moves_on_without_a_record_and_ends_at_the_first_unlabelled_item() -> None:
    queue = labelled_queue("a", "b")
    queue.go_back()
    queue.go_back()
    queue.keep_as_is()
    assert current_id(queue) == "b"
    assert queue.current_label == make_label("b", minutes=1)
    queue.keep_as_is()
    assert current_id(queue) == "c"
    assert queue.current_label is None
    assert queue.labelled == 2


def test_keep_as_is_at_the_frontier_does_nothing() -> None:
    queue = labelled_queue("a")
    queue.keep_as_is()
    assert current_id(queue) == "b"


def test_going_back_after_the_last_item_reopens_it() -> None:
    queue = labelled_queue("a", "b", "c", "d")
    queue.go_back()
    assert current_id(queue) == "d"


def test_going_back_works_after_a_resume_and_with_nothing_labelled_it_does_nothing() -> None:
    resumed = ItemQueue(items(), {"a": make_label("a", minutes=0), "b": make_label("b", minutes=1)})
    resumed.go_back()
    assert current_id(resumed) == "b"
    fresh = ItemQueue(items(), {})
    fresh.go_back()
    assert current_id(fresh) == "a"


def test_a_record_for_another_item_is_refused() -> None:
    queue = ItemQueue(items(), {})
    with pytest.raises(LabelFileMismatchError, match="current item"):
        queue.record(make_label("c"))


def test_a_label_for_an_unknown_pair_id_means_the_wrong_file() -> None:
    with pytest.raises(LabelFileMismatchError, match="1 labelled pair ids"):
        ItemQueue(items(), {"zzz": make_label("zzz")})


def test_a_new_record_is_inserted_in_item_file_order() -> None:
    queue = ItemQueue(items(), {"c": make_label("c", minutes=0)})
    queue.record(make_label("a", minutes=1))
    assert current_id(queue) == "b"
    queue.record(make_label("b", minutes=2))
    queue.go_back()
    assert current_id(queue) == "c"
    queue.go_back()
    assert current_id(queue) == "b"
    queue.go_back()
    assert current_id(queue) == "a"


def test_keep_as_is_reports_whether_an_item_was_reopened() -> None:
    queue = labelled_queue("a", "b")
    assert queue.keep_as_is() is False
    queue.go_back()
    assert queue.keep_as_is() is True
