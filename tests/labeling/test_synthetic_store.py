import stat
from pathlib import Path

import pytest

from banhammer.core.constants import Verdict
from banhammer.labeling import (
    DroppedExample,
    PanelOutcome,
    PilotDirectoryError,
    ScreenReason,
    SyntheticExampleError,
    SyntheticStore,
)
from synthetic_double import example, write_examples


def test_the_examples_are_read_in_file_order_with_and_without_a_parent(tmp_path: Path) -> None:
    written = [
        example("b01-001", parent="<parent>"),
        example("b01-002", verdict=Verdict.V3, severity=3),
    ]
    write_examples(tmp_path, written)
    read = SyntheticStore(tmp_path).read_examples()
    assert read == tuple(written)
    assert [item.parent for item in read] == ["<parent>", None]


def test_a_missing_file_stops_the_read(tmp_path: Path) -> None:
    with pytest.raises(SyntheticExampleError, match="does not exist"):
        SyntheticStore(tmp_path).read_examples()


def test_an_example_id_used_twice_stops_the_read_with_a_count(tmp_path: Path) -> None:
    write_examples(tmp_path, [example("b01-001"), example("b01-001"), example("b01-002")])
    with pytest.raises(SyntheticExampleError, match=r"1 example id\(s\) are used more than once"):
        SyntheticStore(tmp_path).read_examples()


def test_an_invalid_line_stops_the_read_with_its_number_and_never_its_text(tmp_path: Path) -> None:
    good = example("b01-001").model_dump_json()
    bad = example("b01-002").model_copy(update={"target_severity": 0}).model_dump_json()
    (tmp_path / "synthetic_examples.jsonl").write_text(
        f"{good}\n{bad}\n{{broken\n", encoding="utf-8"
    )
    with pytest.raises(SyntheticExampleError, match=r"2 line\(s\) are not valid examples") as error:
        SyntheticStore(tmp_path).read_examples()
    assert "line 2" in str(error.value)
    assert "<b01-002>" not in str(error.value)


def test_the_kept_examples_round_trip_and_the_file_may_be_empty(tmp_path: Path) -> None:
    store = SyntheticStore(tmp_path / "out")
    kept = [example("b01-001", parent="<parent>"), example("b01-003")]
    store.write_kept(kept)
    assert store.read_kept() == tuple(kept)
    store.write_kept([])
    assert store.read_kept() == ()


def test_the_dropped_ids_round_trip(tmp_path: Path) -> None:
    store = SyntheticStore(tmp_path)
    dropped = [
        DroppedExample(
            example_id="b01-002",
            screened=None,
            lead=PanelOutcome.AGREED,
            second=PanelOutcome.NO_ANSWER,
        ),
        DroppedExample(
            example_id="b01-003", screened=ScreenReason.MINOR_EXCLUDED, lead=None, second=None
        ),
    ]
    store.write_dropped(dropped)
    assert store.read_dropped() == tuple(dropped)


def test_the_files_are_private_and_a_directory_that_was_open_is_closed(tmp_path: Path) -> None:
    directory = tmp_path / "out"
    directory.mkdir(mode=0o755)
    directory.chmod(0o755)
    store = SyntheticStore(directory)
    paths = [store.write_kept([example()]), store.write_dropped([])]
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    assert [stat.S_IMODE(path.stat().st_mode) for path in paths] == [0o600, 0o600]


def test_a_directory_that_is_a_link_is_refused_for_writing_and_reading(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "link").symlink_to(real, target_is_directory=True)
    store = SyntheticStore(tmp_path / "link")
    with pytest.raises(PilotDirectoryError, match="symlink"):
        store.write_kept([example()])
    with pytest.raises(PilotDirectoryError, match="symlink"):
        store.read_kept()
    assert list(real.iterdir()) == []


def test_a_file_that_is_a_link_is_not_read(tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere.jsonl"
    write_examples(tmp_path / "elsewhere", [example()])
    elsewhere.symlink_to(tmp_path / "elsewhere" / "synthetic_examples.jsonl")
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "synthetic_examples.jsonl").symlink_to(elsewhere)
    with pytest.raises(PilotDirectoryError, match="symlink"):
        SyntheticStore(tmp_path / "in").read_examples()


def test_the_other_line_boundaries_of_unicode_inside_a_message_do_not_split_a_line(
    tmp_path: Path,
) -> None:
    kept = [
        example("b01-001", message="<one\u2028two\u0085three>", parent="<a\u2029b\x1cc>"),
        example("b01-002", message="<plain>"),
    ]
    store = SyntheticStore(tmp_path)
    store.write_kept(kept)
    assert "\u2028" in (tmp_path / "synthetic_kept.jsonl").read_text(encoding="utf-8")
    assert store.read_kept() == tuple(kept)
    write_examples(tmp_path / "in", kept)
    assert SyntheticStore(tmp_path / "in").read_examples() == tuple(kept)


def test_the_name_of_an_unknown_key_in_a_bad_line_is_clipped_in_the_error(tmp_path: Path) -> None:
    long_key = "k" * 200
    (tmp_path / "synthetic_examples.jsonl").write_text(
        example().model_dump_json()[:-1] + f', "{long_key}": 1}}\n', encoding="utf-8"
    )
    with pytest.raises(SyntheticExampleError) as error:
        SyntheticStore(tmp_path).read_examples()
    assert long_key not in str(error.value)
    assert "line 1" in str(error.value)


def test_a_missing_dropped_or_metrics_file_is_an_error_of_the_store(tmp_path: Path) -> None:
    store = SyntheticStore(tmp_path)
    with pytest.raises(SyntheticExampleError, match="does not exist"):
        store.read_dropped()
    with pytest.raises(SyntheticExampleError, match="does not exist"):
        store.read_metrics()
