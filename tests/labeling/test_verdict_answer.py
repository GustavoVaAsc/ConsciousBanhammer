import json

import pytest

from banhammer.core.constants import SEVERITIES, Verdict
from banhammer.labeling import (
    MAX_CITED_RULES,
    VerdictAnswer,
    verdict_answer_model,
    verdict_response_schema,
)

IDS = ["x-01", "x-02", "x-03"]


def answer_json(**overrides: object) -> str:
    fields: dict[str, object] = {
        "verdict": "V1",
        "severity": 1,
        "rule_ids": ["x-01"],
        "discretion_used": False,
    }
    return json.dumps(fields | overrides)


def test_a_valid_answer_is_read_in_the_order_of_the_schema_with_the_verdict_first() -> None:
    answer = VerdictAnswer.model_validate_json(answer_json())
    assert answer.verdict is Verdict.V1
    assert (answer.severity, answer.rule_ids) == (1, ("x-01",))
    assert list(VerdictAnswer.model_fields) == [
        "verdict",
        "severity",
        "rule_ids",
        "discretion_used",
    ]


def test_an_answer_written_back_has_the_verdict_first_and_no_confidence() -> None:
    answer = VerdictAnswer.model_validate_json(answer_json())
    assert answer.model_dump_json() == (
        '{"verdict":"V1","severity":1,"rule_ids":["x-01"],"discretion_used":false}'
    )


def test_a_pass_has_severity_zero_and_no_rule_ids() -> None:
    answer = VerdictAnswer.model_validate_json(answer_json(rule_ids=[], verdict="V0", severity=0))
    assert answer.rule_ids == ()


@pytest.mark.parametrize("verdict", list(Verdict))
@pytest.mark.parametrize("severity", SEVERITIES)
def test_only_the_pairs_of_the_grid_are_accepted(verdict: Verdict, severity: int) -> None:
    rule_ids = [] if verdict is Verdict.V0 else ["x-01"]
    text = answer_json(rule_ids=rule_ids, verdict=verdict.value, severity=severity)
    if verdict.admits(severity):
        assert VerdictAnswer.model_validate_json(text).severity == severity
    else:
        with pytest.raises(ValueError, match="validation error"):
            VerdictAnswer.model_validate_json(text)


@pytest.mark.parametrize(
    "text",
    [
        answer_json(rule_ids=["x-01"], verdict="V0", severity=0),
        answer_json(rule_ids=[]),
        answer_json(rule_ids=["x-01", "x-01"]),
        answer_json(rule_ids=[f"x-{n:02d}" for n in range(MAX_CITED_RULES + 1)]),
        answer_json(confidence=0.9),
        answer_json(severity="1"),
        answer_json(verdict="v1"),
        answer_json(discretion_used="false"),
        answer_json(why="because"),
        '{"verdict":"V1"}',
        "not json",
    ],
)
def test_a_malformed_answer_is_refused(text: str) -> None:
    with pytest.raises(ValueError, match="validation error"):
        VerdictAnswer.model_validate_json(text)


def test_an_answer_model_of_a_ruleset_refuses_a_rule_id_outside_it() -> None:
    model = verdict_answer_model(IDS)
    assert model.model_validate_json(answer_json(rule_ids=["x-02", "x-01"])).rule_ids == (
        "x-02",
        "x-01",
    )
    with pytest.raises(ValueError, match="not in the ruleset"):
        model.model_validate_json(answer_json(rule_ids=["x-01", "y-01"]))


def test_the_answer_models_of_two_rulesets_do_not_share_their_ids() -> None:
    first, second = verdict_answer_model(["a-01"]), verdict_answer_model(["b-01"])
    assert first.model_validate_json(answer_json(rule_ids=["a-01"]))
    with pytest.raises(ValueError, match="not in the ruleset"):
        second.model_validate_json(answer_json(rule_ids=["a-01"]))


def branches(schema: dict[str, object]) -> list[dict[str, dict[str, dict[str, object]]]]:
    any_of = schema["anyOf"]
    assert isinstance(any_of, list)
    return any_of


def test_the_schema_has_one_branch_per_verdict_and_only_the_severities_of_the_grid() -> None:
    found = {
        branch["properties"]["verdict"]["const"]: branch["properties"]["severity"]["enum"]
        for branch in branches(verdict_response_schema(IDS))
    }
    assert found == {verdict.value: sorted(verdict.valid_severities) for verdict in Verdict}


def test_the_schema_writes_the_verdict_first_then_the_severity_then_the_rules_then_discretion() -> (
    None
):
    for branch in branches(verdict_response_schema(IDS)):
        order = ["verdict", "severity", "rule_ids", "discretion_used"]
        assert list(branch["properties"]) == order
        assert branch["required"] == order  # type: ignore[comparison-overlap]
        assert branch["additionalProperties"] is False  # type: ignore[comparison-overlap]
    assert list(VerdictAnswer.model_fields) == [
        "verdict",
        "severity",
        "rule_ids",
        "discretion_used",
    ]


def test_the_schema_has_no_confidence_field() -> None:
    assert "confidence" not in json.dumps(verdict_response_schema(IDS))


def test_the_schema_names_the_given_ids_and_bounds_the_citations_by_verdict() -> None:
    for branch in branches(verdict_response_schema(IDS)):
        rule_ids = branch["properties"]["rule_ids"]
        assert rule_ids["items"] == {"enum": IDS}
        if branch["properties"]["verdict"]["const"] == "V0":
            assert (rule_ids["minItems"], rule_ids["maxItems"]) == (0, 0)
        else:
            assert (rule_ids["minItems"], rule_ids["maxItems"]) == (1, len(IDS))


def test_the_schema_cites_no_more_rules_than_the_answer_may() -> None:
    many = [f"x-{n:02d}" for n in range(MAX_CITED_RULES + 3)]
    for branch in branches(verdict_response_schema(many)):
        if branch["properties"]["verdict"]["const"] != "V0":
            assert branch["properties"]["rule_ids"]["maxItems"] == MAX_CITED_RULES


def test_the_schema_is_an_object_at_the_top_level() -> None:
    schema = verdict_response_schema(IDS)
    assert schema["type"] == "object"
    assert all(branch["type"] == "object" for branch in branches(schema))  # type: ignore[comparison-overlap]


def test_the_schema_is_inline_and_a_json_document() -> None:
    schema = verdict_response_schema(IDS)
    assert "$ref" not in json.dumps(schema)
    assert json.loads(json.dumps(schema)) == schema


def test_every_answer_the_schema_admits_is_one_the_model_accepts() -> None:
    for branch in branches(verdict_response_schema(IDS)):
        verdict = branch["properties"]["verdict"]["const"]
        for severity in branch["properties"]["severity"]["enum"]:
            rule_ids = [] if verdict == "V0" else ["x-01"]
            text = answer_json(rule_ids=rule_ids, verdict=verdict, severity=severity)
            assert verdict_answer_model(IDS).model_validate_json(text).severity == severity
