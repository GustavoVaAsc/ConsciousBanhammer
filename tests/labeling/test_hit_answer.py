import json

import pytest

from banhammer.labeling import HitAnswer, HitLabel, hit_response_schema


def test_an_answer_is_one_yes_or_no_and_nothing_else() -> None:
    assert HitAnswer.model_validate_json('{"verdict": "yes"}').verdict is HitLabel.YES
    assert HitAnswer.model_validate_json('{"verdict": "no"}').verdict is HitLabel.NO


@pytest.mark.parametrize(
    "text",
    [
        '{"verdict": "maybe"}',
        '{"verdict": "Yes"}',
        '{"verdict": true}',
        '{"verdict": "yes", "why": "x"}',
        "{}",
        "not json",
    ],
)
def test_anything_else_is_refused(text: str) -> None:
    with pytest.raises(ValueError, match="validation error"):
        HitAnswer.model_validate_json(text)


def test_the_schema_lists_the_labels_inline_with_no_reference_and_no_prose() -> None:
    schema = hit_response_schema()
    assert schema["properties"]["verdict"]["enum"] == ["yes", "no"]
    assert schema["required"] == ["verdict"]
    assert schema["additionalProperties"] is False
    assert "$ref" not in json.dumps(schema)
    assert "description" not in json.dumps(schema)


def test_an_example_is_written_as_the_judge_is_to_write_it() -> None:
    assert HitAnswer(verdict=HitLabel.YES).model_dump_json() == '{"verdict":"yes"}'
