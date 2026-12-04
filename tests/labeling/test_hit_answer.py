import json

import pytest

from banhammer.labeling import (
    EvidenceHitAnswer,
    HitAnswer,
    HitLabel,
    hit_evidence_response_schema,
    hit_response_schema,
)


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


def test_an_evidence_answer_is_a_quote_and_then_yes_or_no() -> None:
    answer = EvidenceHitAnswer.model_validate_json('{"evidence": "buy now", "verdict": "yes"}')
    assert (answer.evidence, answer.verdict) == ("buy now", HitLabel.YES)
    assert isinstance(answer, HitAnswer)
    empty = EvidenceHitAnswer.model_validate_json('{"evidence": "", "verdict": "no"}')
    assert (empty.evidence, empty.verdict) == ("", HitLabel.NO)


@pytest.mark.parametrize(
    "text",
    [
        '{"verdict": "yes"}',
        '{"evidence": "x"}',
        '{"evidence": 3, "verdict": "no"}',
        '{"evidence": null, "verdict": "no"}',
        '{"evidence": "x", "verdict": "maybe"}',
        '{"evidence": "x", "verdict": "yes", "why": "x"}',
    ],
)
def test_an_evidence_answer_with_a_missing_wrong_or_extra_field_is_refused(text: str) -> None:
    with pytest.raises(ValueError, match="validation error"):
        EvidenceHitAnswer.model_validate_json(text)


def test_the_evidence_schema_writes_the_quote_before_the_verdict_with_no_reference() -> None:
    schema = hit_evidence_response_schema()
    assert list(schema["properties"]) == ["evidence", "verdict"]
    assert schema["required"] == ["evidence", "verdict"]
    assert schema["properties"]["evidence"] == {"type": "string", "maxLength": 200}
    assert schema["properties"]["verdict"]["enum"] == ["yes", "no"]
    assert schema["additionalProperties"] is False
    assert schema["title"] != hit_response_schema()["title"]
    assert "$ref" not in json.dumps(schema)


def test_a_quote_of_at_most_200_characters_is_accepted_and_a_longer_one_is_not() -> None:
    longest = json.dumps({"evidence": "x" * 200, "verdict": "yes"})
    assert len(EvidenceHitAnswer.model_validate_json(longest).evidence) == 200
    with pytest.raises(ValueError, match="evidence"):
        EvidenceHitAnswer.model_validate_json(json.dumps({"evidence": "x" * 201, "verdict": "yes"}))
