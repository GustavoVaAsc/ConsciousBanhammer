import contextlib
import errno
import fcntl
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

from banhammer.labeling import CachedCall, CallCache, CallCacheError, CallOutcome
from banhammer.labeling.call_cache import OPEN_FLAGS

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
    assert len(cache) == 1
    cache.close()
    assert CallCache(path).get("bad") is None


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
    cache.close()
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
    cache.close()
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1
    assert CallCache(path).get("c") is not None


def test_a_complete_last_line_missing_only_its_newline_is_kept(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    path.write_text(line(call("a")).rstrip("\n"), encoding="utf-8")
    cache = CallCache(path)
    assert cache.get("a") is not None
    cache.put(call("b"))
    cache.close()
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


def open_on(path: Path) -> int:
    descriptors = list(Path("/proc/self/fd").iterdir())
    links = []
    for descriptor in descriptors:
        with contextlib.suppress(FileNotFoundError):
            links.append(descriptor.readlink())
    return links.count(path)


def test_a_restored_world_readable_file_is_made_private(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    path.write_text(line(call("a")), encoding="utf-8")
    path.chmod(0o644)
    cache = CallCache(path)
    assert path.stat().st_mode & 0o777 == 0o600
    assert cache.get("a") == call("a")


def test_a_fifo_is_refused_as_not_a_regular_file(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    os.mkfifo(path)
    with pytest.raises(CallCacheError, match="regular file"):
        CallCache(path)
    assert open_on(path) == 0


def test_a_directory_is_refused_as_not_a_regular_file(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    path.mkdir()
    with pytest.raises(CallCacheError, match="regular file"):
        CallCache(path)


def test_a_second_writer_on_one_file_is_refused_by_name_without_content(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    first = CallCache(path)
    first.put(call("secret-key"))
    with pytest.raises(CallCacheError, match="another process") as error:
        CallCache(path)
    assert str(path) in str(error.value)
    assert "secret-key" not in str(error.value)
    assert open_on(path) == 1
    first.put(call("b"))
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


def test_closing_the_writer_releases_the_lock(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    first = CallCache(path)
    first.put(call("a"))
    first.close()
    second = CallCache(path)
    second.put(call("b"))
    assert len(second) == 2


def test_a_writer_in_another_process_blocks_this_one(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    # https://docs.python.org/3/library/subprocess.html: fixed argument list, no shell
    holder = subprocess.Popen(  # noqa: S603
        [
            sys.executable,
            "-c",
            "import fcntl, os, sys\n"
            "fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT)\n"
            "fcntl.flock(fd, fcntl.LOCK_EX)\n"
            "print('locked', flush=True)\n"
            "sys.stdin.readline()\n",
            str(path),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "locked"
        with pytest.raises(CallCacheError, match="another process"):
            CallCache(path)
    finally:
        holder.communicate("\n", timeout=10)


def test_a_corrupt_file_releases_its_lock_so_the_fixed_file_opens_in_process(
    tmp_path: Path,
) -> None:
    path = tmp_path / "calls.jsonl"
    path.write_text("not json\n" + line(call("a")), encoding="utf-8")
    with pytest.raises(CallCacheError, match="line 1") as error:
        CallCache(path)
    assert open_on(path) == 0
    path.write_text(line(call("a")), encoding="utf-8")
    assert CallCache(path).get("a") == call("a")
    assert error.value is not None


def test_a_file_of_another_owner_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "calls.jsonl"
    path.write_text(line(call("secret-key")), encoding="utf-8")
    monkeypatch.setattr(os, "geteuid", lambda: path.stat().st_uid + 1)
    with pytest.raises(CallCacheError, match="owned by the user running") as error:
        CallCache(path)
    assert str(path) in str(error.value)
    assert "secret-key" not in str(error.value)
    assert open_on(path) == 0
    assert path.stat().st_mode & 0o777 != 0o000


def test_a_file_with_another_hard_link_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    path.write_text(line(call("a")), encoding="utf-8")
    os.link(path, tmp_path / "elsewhere.jsonl")
    with pytest.raises(CallCacheError, match="hard link"):
        CallCache(path)
    assert open_on(path) == 0


def test_a_lock_failure_other_than_contention_is_wrapped_with_its_reason_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(descriptor: int, operation: int) -> None:
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(fcntl, "flock", fail)
    path = tmp_path / "calls.jsonl"
    with pytest.raises(
        CallCacheError, match=r"cannot lock or chmod the call cache \(No locks available\)"
    ) as error:
        CallCache(path)
    assert str(path) in str(error.value)
    assert open_on(path) == 0


def test_a_chmod_failure_is_wrapped_with_its_reason_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(descriptor: int, mode: int) -> None:
        raise PermissionError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(os, "fchmod", fail)
    path = tmp_path / "calls.jsonl"
    with pytest.raises(CallCacheError, match=r"\(Operation not permitted\)"):
        CallCache(path)
    assert open_on(path) == 0


def test_the_file_is_opened_without_blocking_or_becoming_a_controlling_terminal() -> None:
    assert OPEN_FLAGS & os.O_NONBLOCK
    assert OPEN_FLAGS & os.O_NOCTTY


def test_a_file_replaced_during_the_run_is_not_written_to(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    cache = CallCache(path)
    cache.put(call("a"))
    replacement = tmp_path / "replacement.jsonl"
    replacement.write_text("", encoding="utf-8")
    replacement.replace(path)
    with pytest.raises(CallCacheError, match="replaced during the run") as error:
        cache.put(call("b"))
    assert str(path) in str(error.value)
    assert path.read_text(encoding="utf-8") == ""


def test_a_file_removed_during_the_run_is_not_written_to(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    cache = CallCache(path)
    path.unlink()
    with pytest.raises(CallCacheError, match="replaced during the run"):
        cache.put(call("a"))
    assert len(cache) == 0


def test_a_symlink_swapped_in_during_the_run_is_not_followed(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    cache = CallCache(path)
    target = tmp_path / "elsewhere.jsonl"
    target.write_text("", encoding="utf-8")
    path.unlink()
    path.symlink_to(target)
    with pytest.raises(CallCacheError, match="replaced during the run"):
        cache.put(call("a"))
    assert target.read_text(encoding="utf-8") == ""


def test_a_path_that_cannot_be_inspected_counts_as_replaced(tmp_path: Path) -> None:
    directory = tmp_path / "cache"
    path = directory / "calls.jsonl"
    cache = CallCache(path)
    directory.rename(tmp_path / "moved")
    directory.write_text("not a directory", encoding="utf-8")
    with pytest.raises(CallCacheError, match="replaced during the run") as error:
        cache.put(call("a"))
    assert error.value.__cause__ is None


def test_a_failed_open_is_wrapped_with_its_reason_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(path: object, flags: int, mode: int) -> int:
        raise PermissionError(errno.EACCES, "Permission denied", str(path))

    monkeypatch.setattr(os, "open", fail)
    path = tmp_path / "calls.jsonl"
    with pytest.raises(
        CallCacheError, match=r"cannot open the call cache \(Permission denied\)"
    ) as e:
        CallCache(path)
    assert str(path) in str(e.value)
    assert e.value.__cause__ is None


def test_a_failed_write_is_wrapped_with_its_reason_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = CallCache(tmp_path / "calls.jsonl")

    def fail(descriptor: int) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "fsync", fail)
    with pytest.raises(
        CallCacheError, match=r"cannot write the call cache \(No space left on device\)"
    ):
        cache.put(call("secret-key"))
