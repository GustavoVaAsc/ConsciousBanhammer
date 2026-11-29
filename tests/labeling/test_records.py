import pytest
from pydantic import ValidationError

from banhammer.labeling import JudgeCompletion, JudgeRequest
from judge_double import request_for


def test_the_same_request_has_the_same_key() -> None:
    assert request_for("!play x").cache_key() == request_for("!play x").cache_key()


def test_the_key_is_a_sha256_hex_digest() -> None:
    assert len(request_for("!play x").cache_key()) == 64


@pytest.mark.parametrize(
    "change",
    [
        {"model": "other"},
        {"revision": "0" * 40},
        {"prompt_version": "test-v2"},
        {"system": "another system prompt"},
        {"user": "another message"},
        {"response_schema": {"type": "string"}},
        {"temperature": 0.7},
        {"max_tokens": 64},
    ],
)
def test_every_field_is_part_of_the_key(change: dict[str, object]) -> None:
    base = request_for("!play x")
    changed = JudgeRequest.model_validate(base.model_dump() | change)
    assert changed.cache_key() != base.cache_key()


def test_the_key_does_not_depend_on_the_order_of_schema_keys() -> None:
    base = request_for("!play x")
    forward = base.model_copy(update={"response_schema": {"a": 1, "b": 2}})
    backward = base.model_copy(update={"response_schema": {"b": 2, "a": 1}})
    assert forward.cache_key() == backward.cache_key()


@pytest.mark.parametrize(
    "change",
    [
        {"cost": -1.0},
        {"cost": float("nan")},
        {"cost": float("inf")},
        {"seconds": -0.1},
        {"prompt_tokens": -1},
        {"completion_tokens": -1},
    ],
    ids=[
        "negative-cost",
        "nan-cost",
        "inf-cost",
        "negative-seconds",
        "neg-prompt",
        "neg-completion",
    ],
)
def test_a_completion_rejects_costs_and_counts_that_would_corrupt_a_budget(
    change: dict[str, object],
) -> None:
    values: dict[str, object] = {
        "content": "{}",
        "prompt_tokens": 1,
        "completion_tokens": 1,
        "cost": 1.0,
        "seconds": 0.1,
    }
    with pytest.raises(ValidationError):
        JudgeCompletion.model_validate(values | change)


def test_a_cost_written_as_nan_in_json_is_refused() -> None:
    text = '{"content": "", "prompt_tokens": 1, "completion_tokens": 1, "cost": NaN, "seconds": 0}'
    with pytest.raises(ValidationError):
        JudgeCompletion.model_validate_json(text)
