import hashlib
import json

import pytest
from pydantic import ValidationError

from banhammer.labeling import (
    CachedCall,
    GeneratedToken,
    JudgeCompletion,
    JudgeRequest,
    TokenAlternative,
)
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
        {"top_logprobs": 5},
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


def test_a_request_without_logprobs_keeps_the_key_it_had_before_the_field_existed() -> None:
    request = request_for("!play x")
    earlier = json.dumps(
        {
            "model": request.model,
            "revision": request.revision,
            "prompt_version": request.prompt_version,
            "system": request.system,
            "user": request.user,
            "response_schema": request.response_schema,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    assert request.top_logprobs == 0
    assert request.cache_key() == hashlib.sha256(earlier.encode("utf-8")).hexdigest()


def test_a_negative_number_of_logprobs_is_refused() -> None:
    with pytest.raises(ValidationError):
        JudgeRequest.model_validate(request_for("!play x").model_dump() | {"top_logprobs": -1})


def test_a_stored_call_from_before_logprobs_loads_with_none() -> None:
    line = (
        '{"content":"{}","prompt_tokens":1,"completion_tokens":1,"cost":1.0,"seconds":0.1,'
        '"outcome":"answered","key":"k","model":"m","revision":"r","prompt_version":"p"}'
    )
    assert CachedCall.model_validate_json(line).token_logprobs == ()


def test_a_logprob_must_not_be_above_zero() -> None:
    with pytest.raises(ValidationError):
        TokenAlternative.model_validate({"token": "x", "logprob": 0.5})
    with pytest.raises(ValidationError):
        GeneratedToken.model_validate({"token": "x", "logprob": 1000.0, "top": []})
    assert TokenAlternative.model_validate({"token": "x", "logprob": 0.0}).logprob == 0.0


def test_the_number_of_logprobs_asked_for_is_bounded() -> None:
    values = request_for("!play x").model_dump()
    with pytest.raises(ValidationError):
        JudgeRequest.model_validate(values | {"top_logprobs": 21})
    assert JudgeRequest.model_validate(values | {"top_logprobs": 20}).top_logprobs == 20


OLD_LINE = (
    '{"content":"{}","prompt_tokens":1,"completion_tokens":1,"cost":1.0,"seconds":0.1,'
    '"outcome":"answered","key":"k","model":"m","revision":"r","prompt_version":"p"}'
)


def test_a_stored_call_from_before_the_cached_figure_loads_with_none() -> None:
    assert CachedCall.model_validate_json(OLD_LINE).cached_prompt_tokens is None


def test_a_call_without_a_cached_figure_is_stored_as_it_always_was() -> None:
    stored = CachedCall.model_validate_json(OLD_LINE)
    assert "cached_prompt_tokens" not in json.loads(stored.model_dump_json())
    assert "cached_prompt_tokens" not in stored.model_dump()


def test_a_known_cached_figure_is_stored_and_read_back_even_when_zero() -> None:
    for known in (0, 7):
        stored = CachedCall.model_validate_json(OLD_LINE).model_copy(
            update={"cached_prompt_tokens": known}
        )
        again = CachedCall.model_validate_json(stored.model_dump_json())
        assert json.loads(stored.model_dump_json())["cached_prompt_tokens"] == known
        assert again.cached_prompt_tokens == known


def test_a_negative_cached_figure_is_refused() -> None:
    line = OLD_LINE.replace('"seconds"', '"cached_prompt_tokens":-1,"seconds"')
    with pytest.raises(ValidationError):
        CachedCall.model_validate_json(line)
