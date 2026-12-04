from pathlib import Path

import pytest
from pydantic import ValidationError

from banhammer.annotation import AppArguments
from banhammer.annotation.constants import DEFAULT_PORT


def parse(*extra: str) -> AppArguments:
    return AppArguments.parse(["--items", "i", "--output", "o", *extra])


def test_the_arguments_are_read_and_the_port_has_a_default() -> None:
    arguments = AppArguments.parse(
        ["--items", "in.jsonl", "--output", "out.jsonl", "--annotator", "owner-1"]
    )
    assert arguments.items == Path("in.jsonl")
    assert arguments.output == Path("out.jsonl")
    assert arguments.annotator == "owner-1"
    assert arguments.port == DEFAULT_PORT


def test_a_missing_required_argument_exits() -> None:
    with pytest.raises(SystemExit):
        AppArguments.parse(["--items", "in.jsonl", "--output", "out.jsonl"])


def test_a_port_outside_the_range_is_refused() -> None:
    with pytest.raises(ValidationError):
        parse("--annotator", "x", "--port", "70000")


@pytest.mark.parametrize("name", ["Jane Doe", "jane@example.com", "UPPER", "", "a" * 33, "a b"])
def test_an_annotator_that_is_not_a_pseudonym_is_refused(name: str) -> None:
    with pytest.raises(ValidationError):
        parse("--annotator", name)


def test_a_pseudonym_at_the_length_limit_is_accepted() -> None:
    assert parse("--annotator", "a_b-9" + "x" * 27).annotator.startswith("a_b-9")
