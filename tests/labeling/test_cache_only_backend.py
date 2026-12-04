import pytest

from banhammer.labeling import CacheMissError, CacheOnlyBackend, JudgeUnavailableError
from judge_double import request_for


def backend() -> CacheOnlyBackend:
    return CacheOnlyBackend("hit_bakeoff_calls.jsonl", "run labeling_hit_bakeoff")


def test_it_is_never_ready_and_says_which_cache_misses_and_what_fills_it() -> None:
    with pytest.raises(CacheMissError, match=r"hit_bakeoff_calls\.jsonl.*run labeling_hit_bakeoff"):
        backend().ensure_ready()


def test_it_never_answers_a_request() -> None:
    with pytest.raises(CacheMissError, match="never calls a judge"):
        backend().complete(request_for("!x"))


def test_a_cache_miss_is_a_stop_of_the_run_not_a_failure_of_one_pair() -> None:
    assert issubclass(CacheMissError, JudgeUnavailableError)
