from pathlib import Path

import pytest
from pydantic import ValidationError

from annotation_items import START, make_label
from banhammer.core.constants import Verdict
from banhammer.core.errors import HumanLabelFileError
from banhammer.core.records import HumanLabelReader, HumanVerdictLabel


def write_lines(path: Path, labels: list[HumanVerdictLabel]) -> None:
    path.write_text("".join(label.model_dump_json() + "\n" for label in labels), encoding="utf-8")


def test_the_record_has_exactly_the_agreed_fields_and_none_for_message_text() -> None:
    assert set(HumanVerdictLabel.model_fields) == {
        "pair_id",
        "verdict",
        "severity",
        "rule_ids",
        "discretion_used",
        "skipped",
        "labelled_at",
        "annotator",
    }


@pytest.mark.parametrize(
    ("verdict", "severity", "rule_ids"),
    [
        (Verdict.V0, 0, ()),
        (Verdict.V1, 1, ("a",)),
        (Verdict.V1, 2, ("a", "b")),
        (Verdict.V2, 3, ("a",)),
        (Verdict.V3, 1, ("a",)),
    ],
)
def test_a_label_on_the_grid_is_accepted(
    verdict: Verdict, severity: int, rule_ids: tuple[str, ...]
) -> None:
    label = make_label("p", verdict=verdict, severity=severity, rule_ids=rule_ids)
    assert label.rule_ids == rule_ids


@pytest.mark.parametrize(
    ("verdict", "severity", "rule_ids"),
    [
        (Verdict.V0, 1, ()),
        (Verdict.V0, 0, ("a",)),
        (Verdict.V1, 3, ("a",)),
        (Verdict.V1, 0, ("a",)),
        (Verdict.V2, 1, ()),
        (Verdict.V3, None, ("a",)),
        (Verdict.V2, 2, ("a", "a")),
    ],
)
def test_a_label_off_the_grid_or_with_wrong_citations_is_refused(
    verdict: Verdict, severity: int | None, rule_ids: tuple[str, ...]
) -> None:
    with pytest.raises(ValidationError):
        make_label("p", verdict=verdict, severity=severity, rule_ids=rule_ids)


def test_a_skipped_record_carries_no_label_at_all() -> None:
    empty = make_label("p", verdict=None, severity=None, rule_ids=())
    assert empty.skipped
    payload = empty.model_dump(mode="json")
    for broken in (
        {"skipped": False},
        {"severity": 1},
        {"rule_ids": ["a"]},
        {"discretion_used": True},
    ):
        with pytest.raises(ValidationError):
            HumanVerdictLabel.model_validate({**payload, **broken})


def test_a_label_with_a_verdict_cannot_be_marked_skipped() -> None:
    payload = make_label("p").model_dump(mode="json")
    with pytest.raises(ValidationError):
        HumanVerdictLabel.model_validate({**payload, "skipped": True})


@pytest.mark.parametrize("name", ["owner", "a_b-9", "x" * 32])
def test_a_pseudonym_is_accepted(name: str) -> None:
    payload = make_label("p").model_dump(mode="json")
    assert HumanVerdictLabel.model_validate({**payload, "annotator": name}).annotator == name


@pytest.mark.parametrize("name", ["", "Jane Doe", "UPPER", "a@b.c", "x" * 33, "a\nb"])
def test_an_annotator_that_is_not_a_pseudonym_is_refused(name: str) -> None:
    payload = make_label("p").model_dump(mode="json")
    with pytest.raises(ValidationError):
        HumanVerdictLabel.model_validate({**payload, "annotator": name})


def test_the_record_refuses_unknown_keys_naive_times_and_changes() -> None:
    label = make_label("p")
    payload = label.model_dump(mode="json")
    with pytest.raises(ValidationError):
        HumanVerdictLabel.model_validate({**payload, "message": "x"})
    with pytest.raises(ValidationError):
        HumanVerdictLabel.model_validate({**payload, "labelled_at": "2026-12-03T12:00:00"})
    with pytest.raises(ValidationError):
        label.severity = 2  # type: ignore[misc]


def test_a_missing_file_has_no_records(tmp_path: Path) -> None:
    assert HumanLabelReader().read_all(tmp_path / "absent.jsonl") == ()


def test_a_later_record_supersedes_an_earlier_one_of_the_same_pair(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    first = make_label("p", severity=1, minutes=0)
    other = make_label("q", minutes=1)
    corrected = make_label("p", severity=2, minutes=2)
    write_lines(path, [first, other, corrected])
    reader = HumanLabelReader()
    assert reader.read_all(path) == (first, other, corrected)
    resolved = reader.read_resolved(path)
    assert resolved == {"q": other, "p": corrected}
    assert list(resolved) == ["q", "p"]


def test_resolution_follows_file_order_not_the_clock() -> None:
    later = make_label("p", severity=2, minutes=5)
    earlier_but_written_last = make_label("p", severity=1, minutes=1)
    resolved = HumanLabelReader().resolve([later, earlier_but_written_last])
    assert resolved["p"].severity == 1
    assert resolved["p"].labelled_at == START.replace(minute=1)


def test_keys_follow_the_last_write_even_when_the_clock_is_skewed() -> None:
    records = [
        make_label("a", minutes=30),
        make_label("b", minutes=20),
        make_label("a", severity=2, minutes=10),
        make_label("c", minutes=0),
    ]
    resolved = HumanLabelReader().resolve(records)
    assert list(resolved) == ["b", "a", "c"]
    assert resolved["a"].severity == 2


def test_an_invalid_line_is_named_by_number_and_not_quoted(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    path.write_text(
        make_label("p").model_dump_json() + '\n{"pair_id": "SECRET-TEXT"}\n', encoding="utf-8"
    )
    with pytest.raises(HumanLabelFileError, match="line 2") as caught:
        HumanLabelReader().read_all(path)
    assert "SECRET-TEXT" not in str(caught.value)


def test_a_line_that_is_not_utf8_is_a_file_error_with_its_number(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    path.write_bytes(make_label("p").model_dump_json().encode() + b"\n\xff\xfe\n")
    with pytest.raises(HumanLabelFileError, match="line 2 is not valid UTF-8"):
        HumanLabelReader().read_all(path)
