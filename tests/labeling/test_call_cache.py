import logging
from pathlib import Path

import pytest

from banhammer.labeling import CachedCall, CallCache, CallCacheError, CallOutcome

TRIPLE = ("m", "r", "v1")


def call(
    key: str,
    content: str = '{"is_bot_command": true}',
    cost: float = 1.0,
    outcome: CallOutcome = CallOutcome.ANSWERED,
    prompt_version: str = "v1",
) -> CachedCall:
    return CachedCall(
        content=content,
        prompt_tokens=10,
        completion_tokens=2,
        cost=cost,
        seconds=0.1,
        outcome=outcome,
        key=key,
        model="m",
        revision="r",
        prompt_version=prompt_version,
    )


def line(stored: CachedCall) -> str:
    return stored.model_dump_json() + "\n"


def test_a_missing_file_is_created_empty_so_a_persisted_output_always_exists(
    tmp_path: Path,
) -> None:
    path = tmp_path / "nested" / "calls.jsonl"
    cache = CallCache(path)
    assert path.read_text(encoding="utf-8") == ""
    assert len(cache) == 0
    assert cache.get("k") is None
    assert cache.cost_of(*TRIPLE) == 0


def test_a_stored_call_is_returned_by_its_key(tmp_path: Path) -> None:
    cache = CallCache(tmp_path / "calls.jsonl")
    cache.put(call("k"))
    assert cache.get("k") == call("k")
    assert cache.get("other") is None
    assert len(cache) == 1


def test_calls_survive_a_new_instance(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    CallCache(path).put(call("a", cost=1.5))
    CallCache(path).put(call("b", cost=2.0))
    reloaded = CallCache(path)
    assert reloaded.get("a") == call("a", cost=1.5)
    assert reloaded.get("b") == call("b", cost=2.0)
    assert reloaded.cost_of(*TRIPLE) == 3.5


def test_an_unusable_reply_is_never_served(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    cache = CallCache(path)
    cache.put(call("good"))
    cache.put(call("bad", content="", cost=1, outcome=CallOutcome.MALFORMED))
    assert cache.get("good") is not None
    assert cache.get("bad") is None
    assert CallCache(path).get("bad") is None
    assert len(cache) == 1


def test_the_cost_counts_every_line_of_the_triple_even_a_replaced_or_unusable_one(
    tmp_path: Path,
) -> None:
    path = tmp_path / "calls.jsonl"
    cache = CallCache(path)
    cache.put(call("k", content="", cost=1.0, outcome=CallOutcome.MALFORMED))
    cache.put(call("k", cost=1.0))
    cache.put(call("other-prompt", cost=5.0, prompt_version="v2"))
    assert cache.cost_of(*TRIPLE) == 2.0
    assert cache.cost_of("m", "r", "v2") == 5.0
    assert cache.cost_of("m", "other-revision", "v1") == 0.0
    assert CallCache(path).cost_of(*TRIPLE) == 2.0


def test_each_call_is_one_line_written_at_once(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    cache = CallCache(path)
    cache.put(call("a"))
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1
    cache.put(call("b"))
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


def test_the_file_holds_no_prompt_or_message_text(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    CallCache(path).put(call("k"))
    text = path.read_text(encoding="utf-8")
    assert "system" not in text
    assert "user" not in text


def test_a_corrupt_line_in_the_middle_fails_with_its_number_and_not_its_content(
    tmp_path: Path,
) -> None:
    path = tmp_path / "calls.jsonl"
    path.write_text(line(call("a")) + "SECRET-MESSAGE-TEXT {not json\n" + line(call("b")), "utf-8")
    with pytest.raises(CallCacheError, match="line 2") as error:
        CallCache(path)
    assert "SECRET" not in str(error.value)


def test_a_line_with_unknown_fields_is_corrupt(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    path.write_text('{"key": "a", "extra": 1}\n', encoding="utf-8")
    with pytest.raises(CallCacheError, match="line 1"):
        CallCache(path)


def test_a_torn_last_line_is_dropped_and_logged_by_number_only(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "calls.jsonl"
    whole = line(call("b"))
    path.write_text(line(call("a")) + whole[: len(whole) // 2], encoding="utf-8")
    caplog.set_level(logging.WARNING)
    cache = CallCache(path)
    assert cache.get("a") is not None
    assert cache.get("b") is None
    assert "line 2" in caplog.text
    assert "key" not in caplog.text


def test_a_put_after_a_torn_last_line_does_not_glue_onto_it(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    whole = line(call("b"))
    path.write_text(line(call("a")) + whole[: len(whole) // 2], encoding="utf-8")
    CallCache(path).put(call("c"))
    text = path.read_text(encoding="utf-8")
    assert text.endswith("\n")
    reloaded = CallCache(path)
    assert [reloaded.get(key) is not None for key in ("a", "b", "c")] == [True, False, True]
    assert len(text.splitlines()) == 2


def test_a_file_that_is_one_torn_line_is_emptied_by_the_next_put(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    path.write_text('{"key": "a", "con', encoding="utf-8")
    cache = CallCache(path)
    assert len(cache) == 0
    cache.put(call("c"))
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1
    assert CallCache(path).get("c") is not None


def test_a_complete_last_line_missing_only_its_newline_is_kept(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    path.write_text(line(call("a")).rstrip("\n"), encoding="utf-8")
    cache = CallCache(path)
    assert cache.get("a") is not None
    cache.put(call("b"))
    reloaded = CallCache(path)
    assert reloaded.get("a") is not None
    assert reloaded.get("b") is not None
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


def test_a_symlinked_cache_path_is_refused(tmp_path: Path) -> None:
    target = tmp_path / "elsewhere.jsonl"
    target.write_text("", encoding="utf-8")
    link = tmp_path / "calls.jsonl"
    link.symlink_to(target)
    with pytest.raises(CallCacheError, match="symbolic link"):
        CallCache(link)
    assert target.read_text(encoding="utf-8") == ""


def test_a_dangling_symlink_is_refused_and_creates_nothing_behind_it(tmp_path: Path) -> None:
    target = tmp_path / "elsewhere.jsonl"
    link = tmp_path / "calls.jsonl"
    link.symlink_to(target)
    with pytest.raises(CallCacheError, match="symbolic link"):
        CallCache(link)
    assert not target.exists()


def test_the_file_is_private_to_its_owner(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    CallCache(path)
    assert path.stat().st_mode & 0o777 == 0o600


def test_a_closed_cache_refuses_writes_and_close_is_repeatable(tmp_path: Path) -> None:
    cache = CallCache(tmp_path / "calls.jsonl")
    cache.put(call("a"))
    cache.close()
    cache.close()
    with pytest.raises(CallCacheError, match="closed"):
        cache.put(call("b"))
    assert cache.get("a") is not None


def test_two_caches_on_one_file_append_whole_lines(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    first, second = CallCache(path), CallCache(path)
    first.put(call("a"))
    second.put(call("b"))
    first.put(call("c"))
    assert [CallCache(path).get(key) is not None for key in ("a", "b", "c")] == [True] * 3
