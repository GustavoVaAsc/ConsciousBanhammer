import contextlib
import errno
import fcntl
import json
import logging
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from banhammer.labeling import (
    CachedCall,
    CallCache,
    CallCacheError,
    CallCacheMissingError,
    CallOutcome,
)
from banhammer.labeling.call_cache import OPEN_FLAGS
from banhammer.labeling.constants import PRIVATE_DIRECTORY_MODE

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


def accept_any_directory_owner(status: os.stat_result, directory: Path) -> None:
    return None


def fail_writes_on(monkeypatch: pytest.MonkeyPatch, path: Path, plan: list[int | None]) -> None:
    real_write = os.write

    def write(descriptor: int, data: bytes | memoryview) -> int:
        if plan and os.fstat(descriptor).st_ino == path.stat().st_ino:
            kept = plan.pop(0)
            if kept is None:
                return real_write(descriptor, data)
            if kept:
                real_write(descriptor, bytes(data)[:kept])
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_write(descriptor, data)

    monkeypatch.setattr(os, "write", write)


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
    monkeypatch.setattr(CallCache, "_require_own_directory", accept_any_directory_owner)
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
    real_open = os.open

    def fail(path: object, flags: int, mode: int = 0o777, *, dir_fd: int | None = None) -> int:
        if flags & os.O_DIRECTORY:
            return real_open(path, flags)  # type: ignore[arg-type]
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


def test_a_partial_write_that_fails_is_repaired_before_the_next_put_of_the_same_object(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "calls.jsonl"
    cache = CallCache(path)
    cache.put(call("a"))
    fail_writes_on(monkeypatch, path, [20])
    with pytest.raises(CallCacheError, match="cannot write"):
        cache.put(call("b"))
    assert not path.read_bytes().endswith(b"\n")
    assert cache.get("b") is None
    assert cache.cost_of(*TRIPLE) == 1.0
    cache.put(call("c"))
    cache.close()
    reloaded = CallCache(path)
    assert [reloaded.get(key) is not None for key in ("a", "b", "c")] == [True, False, True]
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


def test_a_put_that_fails_before_any_byte_lands_leaves_whole_lines_and_counts_accepted_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "calls.jsonl"
    cache = CallCache(path)
    cache.put(call("a", cost=1.0))
    size = path.stat().st_size
    fail_writes_on(monkeypatch, path, [0])
    with pytest.raises(CallCacheError, match="cannot write"):
        cache.put(call("b", cost=5.0))
    assert path.stat().st_size == size
    cache.put(call("c", cost=2.0))
    assert cache.cost_of(*TRIPLE) == 3.0
    cache.close()
    text = path.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert len(text.splitlines()) == 2
    reloaded = CallCache(path)
    assert [reloaded.get(key) is not None for key in ("a", "b", "c")] == [True, False, True]
    assert reloaded.cost_of(*TRIPLE) == 3.0


def test_a_failed_put_after_a_dropped_torn_tail_is_repaired_by_the_next_put(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "calls.jsonl"
    whole = line(call("b"))
    path.write_text(line(call("a")) + whole[: len(whole) // 2], encoding="utf-8")
    cache = CallCache(path)
    fail_writes_on(monkeypatch, path, [20])
    with pytest.raises(CallCacheError, match="cannot write"):
        cache.put(call("c"))
    assert not path.read_bytes().endswith(b"\n")
    cache.put(call("d"))
    cache.close()
    reloaded = CallCache(path)
    assert [reloaded.get(key) is not None for key in ("a", "b", "c", "d")] == [
        True,
        False,
        False,
        True,
    ]
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


def test_a_failed_line_after_the_repair_newline_keeps_the_earlier_whole_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "calls.jsonl"
    path.write_text(line(call("a")).rstrip("\n"), encoding="utf-8")
    cache = CallCache(path)
    fail_writes_on(monkeypatch, path, [None, 5])
    with pytest.raises(CallCacheError, match="cannot write"):
        cache.put(call("b"))
    assert path.read_text(encoding="utf-8").startswith(line(call("a")))
    cache.put(call("c"))
    cache.close()
    reloaded = CallCache(path)
    assert [reloaded.get(key) is not None for key in ("a", "b", "c")] == [True, False, True]
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


def test_a_failed_truncate_during_the_repair_changes_nothing_and_is_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "calls.jsonl"
    whole = line(call("b"))
    path.write_text(line(call("a")) + whole[: len(whole) // 2], encoding="utf-8")
    before = path.read_bytes()
    cache = CallCache(path)
    real_ftruncate = os.ftruncate
    failures = [True]

    def fail_once(descriptor: int, length: int) -> None:
        if failures:
            failures.pop()
            raise OSError(errno.EIO, "Input/output error")
        real_ftruncate(descriptor, length)

    monkeypatch.setattr(os, "ftruncate", fail_once)
    with pytest.raises(CallCacheError, match="cannot write"):
        cache.put(call("c"))
    assert path.read_bytes() == before
    cache.put(call("c"))
    cache.close()
    reloaded = CallCache(path)
    assert [reloaded.get(key) is not None for key in ("a", "b", "c")] == [True, False, True]
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


def test_a_file_shorter_than_the_torn_tail_to_repair_is_never_extended(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    whole = line(call("b"))
    first = line(call("a"))
    path.write_text(first + whole[: len(whole) // 2], encoding="utf-8")
    cache = CallCache(path)
    shorter = len(first) // 2
    os.truncate(path, shorter)
    with pytest.raises(CallCacheError, match="shorter than it was loaded") as error:
        cache.put(call("c"))
    assert str(path) in str(error.value)
    assert path.stat().st_size == shorter


def test_an_error_without_a_reason_text_is_named_by_its_type(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = CallCache(tmp_path / "calls.jsonl")

    def fail(descriptor: int) -> None:
        raise OSError

    monkeypatch.setattr(os, "fsync", fail)
    with pytest.raises(CallCacheError, match=r"cannot write the call cache \(OSError\)"):
        cache.put(call("a"))


def test_the_file_is_opened_relative_to_the_checked_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = tmp_path / "cache"
    real_open = os.open
    opened: list[tuple[str, int | None, int | None]] = []

    def record(
        path: str | Path, flags: int, mode: int = 0o777, *, dir_fd: int | None = None
    ) -> int:
        if flags & os.O_CREAT:
            inode = None if dir_fd is None else os.fstat(dir_fd).st_ino
            opened.append((str(path), dir_fd, inode))
        return real_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", record)
    CallCache(directory / "calls.jsonl")
    assert opened == [("calls.jsonl", opened[0][1], directory.stat().st_ino)]
    assert opened[0][1] is not None
    assert open_on(directory) == 0


def test_a_path_in_the_filesystem_root_is_refused() -> None:
    with pytest.raises(CallCacheError, match="must not be the filesystem root"):
        CallCache(Path("/calls.jsonl"))


def test_a_failed_fsync_leaves_no_unindexed_line_for_the_next_put(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "calls.jsonl"
    cache = CallCache(path)
    cache.put(call("a"))
    real_fsync = os.fsync
    failures = [True]

    def fail_once(descriptor: int) -> None:
        if failures:
            failures.pop()
            raise OSError(errno.EIO, "Input/output error")
        real_fsync(descriptor)

    monkeypatch.setattr(os, "fsync", fail_once)
    with pytest.raises(CallCacheError, match="cannot write"):
        cache.put(call("b"))
    cache.put(call("c"))
    cache.close()
    reloaded = CallCache(path)
    assert [reloaded.get(key) is not None for key in ("a", "b", "c")] == [True, False, True]
    assert reloaded.cost_of(*TRIPLE) == 2.0


def test_a_failed_read_of_the_file_is_wrapped_with_its_reason_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(descriptor: int, length: int, offset: int) -> bytes:
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(os, "pread", fail)
    path = tmp_path / "calls.jsonl"
    with pytest.raises(CallCacheError, match=r"cannot read the call cache \(Input/output error\)"):
        CallCache(path)
    assert open_on(path) == 0


def test_a_failed_inspection_of_the_opened_file_is_wrapped_with_its_reason_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "calls.jsonl"
    real_fstat = os.fstat

    def fail(descriptor: int) -> os.stat_result:
        status = real_fstat(descriptor)
        if path.exists() and status.st_ino == path.stat().st_ino:
            raise OSError(errno.EIO, "Input/output error")
        return status

    monkeypatch.setattr(os, "fstat", fail)
    with pytest.raises(
        CallCacheError, match=r"cannot inspect the call cache \(Input/output error\)"
    ):
        CallCache(path)
    assert open_on(path) == 0


def test_a_directory_that_cannot_be_created_is_wrapped_with_its_reason_only(
    tmp_path: Path,
) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("a file", encoding="utf-8")
    path = blocker / "cache" / "calls.jsonl"
    with pytest.raises(CallCacheError, match="cannot create the directory of the call cache") as e:
        CallCache(path)
    assert str(blocker) in str(e.value)
    assert e.value.__cause__ is None


def test_a_created_cache_directory_is_private_whatever_the_umask(tmp_path: Path) -> None:
    previous = os.umask(0)
    try:
        directory = tmp_path / "data" / "cache"
        CallCache(directory / "calls.jsonl")
    finally:
        os.umask(previous)
    assert directory.stat().st_mode & 0o777 == PRIVATE_DIRECTORY_MODE


def test_an_existing_cache_directory_is_made_private_and_its_parent_is_left_alone(
    tmp_path: Path,
) -> None:
    parent = tmp_path / "data"
    directory = parent / "cache"
    directory.mkdir(parents=True)
    parent.chmod(0o755)
    directory.chmod(0o775)
    CallCache(directory / "calls.jsonl")
    assert directory.stat().st_mode & 0o777 == PRIVATE_DIRECTORY_MODE
    assert parent.stat().st_mode & 0o777 == 0o755


def test_a_cache_directory_that_is_a_symlink_is_refused_and_its_target_left_alone(
    tmp_path: Path,
) -> None:
    target = tmp_path / "elsewhere"
    target.mkdir()
    target.chmod(0o755)
    link = tmp_path / "cache"
    link.symlink_to(target)
    with pytest.raises(CallCacheError, match="directory must not be a symbolic link"):
        CallCache(link / "calls.jsonl")
    assert target.stat().st_mode & 0o777 == 0o755
    assert list(target.iterdir()) == []


def test_a_dangling_symlink_as_cache_directory_is_refused(tmp_path: Path) -> None:
    link = tmp_path / "cache"
    link.symlink_to(tmp_path / "nowhere")
    with pytest.raises(CallCacheError, match="directory must not be a symbolic link"):
        CallCache(link / "calls.jsonl")
    assert not (tmp_path / "nowhere").exists()


def test_a_path_without_a_directory_is_refused_and_the_working_directory_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    tmp_path.chmod(0o755)
    with pytest.raises(CallCacheError, match="must include a directory"):
        CallCache(Path("calls.jsonl"))
    assert tmp_path.stat().st_mode & 0o777 == 0o755
    assert not (tmp_path / "calls.jsonl").exists()


def test_a_cache_directory_that_is_a_file_is_refused(tmp_path: Path) -> None:
    directory = tmp_path / "cache"
    directory.write_text("a file", encoding="utf-8")
    with pytest.raises(CallCacheError, match="directory must be a directory"):
        CallCache(directory / "calls.jsonl")


def test_a_cache_directory_of_another_owner_is_refused_and_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = tmp_path / "cache"
    directory.mkdir()
    directory.chmod(0o755)
    monkeypatch.setattr(os, "geteuid", lambda: directory.stat().st_uid + 1)
    with pytest.raises(CallCacheError, match="directory must be owned by the user running") as e:
        CallCache(directory / "calls.jsonl")
    assert str(directory) in str(e.value)
    assert directory.stat().st_mode & 0o777 == 0o755
    assert not (directory / "calls.jsonl").exists()


def test_a_failed_chmod_of_the_directory_is_wrapped_with_its_reason_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_fchmod = os.fchmod

    def fail(descriptor: int, mode: int) -> None:
        if mode == PRIVATE_DIRECTORY_MODE:
            raise PermissionError(errno.EPERM, "Operation not permitted")
        real_fchmod(descriptor, mode)

    monkeypatch.setattr(os, "fchmod", fail)
    with pytest.raises(
        CallCacheError,
        match=r"cannot inspect or chmod the directory of the call cache \(Operation not",
    ):
        CallCache(tmp_path / "cache" / "calls.jsonl")


def test_the_total_cost_sums_every_line_whatever_its_model_and_prompt_version(
    tmp_path: Path,
) -> None:
    path = tmp_path / "calls.jsonl"
    cache = CallCache(path)
    assert cache.total_cost() == 0
    cache.put(call("a", cost=0.25))
    cache.put(call("b", cost=0.5, prompt_version="v2"))
    cache.put(call("c", content="", cost=0.125, outcome=CallOutcome.MALFORMED))
    assert cache.total_cost() == 0.875
    cache.close()
    assert CallCache(path).total_cost() == 0.875


def test_a_cache_opened_without_create_fails_on_a_missing_file_and_creates_nothing(
    tmp_path: Path,
) -> None:
    path = tmp_path / "nested" / "calls.jsonl"
    with pytest.raises(CallCacheMissingError, match="does not exist"):
        CallCache(path, create=False)
    assert not path.parent.exists()
    path.parent.mkdir()
    with pytest.raises(CallCacheMissingError):
        CallCache(path, create=False)
    assert not path.exists()


def test_a_missing_cache_error_is_a_cache_error() -> None:
    assert issubclass(CallCacheMissingError, CallCacheError)


def test_a_cache_opened_without_create_reads_an_existing_file_and_keeps_its_costs(
    tmp_path: Path,
) -> None:
    path = tmp_path / "calls.jsonl"
    first = CallCache(path)
    first.put(call("k1", cost=2.5))
    first.close()
    with contextlib.closing(CallCache(path, create=False)) as again:
        assert again.total_cost() == 2.5
        assert again.get("k1") is not None


def test_the_open_without_create_leaves_out_o_creat_and_nothing_else(tmp_path: Path) -> None:
    flags: list[int] = []
    real_open = os.open

    def recording(
        path: str | Path, flag: int, mode: int = 0o777, *, dir_fd: int | None = None
    ) -> int:
        flags.append(flag)
        return real_open(path, flag, mode, dir_fd=dir_fd)

    path = tmp_path / "calls.jsonl"
    CallCache(path).close()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(os, "open", recording)
        CallCache(path, create=False).close()
    file_flags = flags[-1]
    assert not file_flags & os.O_CREAT
    assert file_flags == OPEN_FLAGS & ~os.O_CREAT
    assert file_flags & os.O_NOFOLLOW


def test_a_symbolic_link_is_still_refused_without_create(tmp_path: Path) -> None:
    target = tmp_path / "real.jsonl"
    CallCache(target).close()
    link = tmp_path / "link.jsonl"
    link.symlink_to(target)
    with pytest.raises(CallCacheError, match="symbolic link"):
        CallCache(link, create=False)


def test_calls_put_from_several_threads_are_all_stored_whole(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    cache = CallCache(path)
    keys = [f"k{number}" for number in range(200)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda key: cache.put(call(key, cost=0.25)), keys))
    cache.close()
    reread = CallCache(path)
    assert len(reread) == len(keys)
    assert reread.total_cost() == 0.25 * len(keys)
    stored = [json.loads(line)["key"] for line in path.read_text().splitlines()]
    assert sorted(stored) == sorted(keys)


def test_a_total_can_be_read_while_calls_of_new_versions_are_put(tmp_path: Path) -> None:
    cache = CallCache(tmp_path / "calls.jsonl")
    versions = [f"v{number}" for number in range(300)]

    def put_all() -> None:
        for version in versions:
            cache.put(call(f"k-{version}", prompt_version=version))

    with ThreadPoolExecutor(max_workers=1) as pool:
        writer = pool.submit(put_all)
        while not writer.done():
            cache.total_cost()
            cache.cost_of("m", "r", "unseen")
        writer.result()
    assert cache.total_cost() == len(versions)


def test_close_waits_for_a_put_that_is_writing_and_then_closes_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "calls.jsonl"
    cache = CallCache(path)
    inside, proceed = threading.Event(), threading.Event()
    order: list[str] = []
    real_append = CallCache._append_durably

    def gated(self: CallCache, descriptor: int, data: bytes) -> None:
        inside.set()
        proceed.wait(timeout=5)
        real_append(self, descriptor, data)
        order.append("written")

    monkeypatch.setattr(CallCache, "_append_durably", gated)

    def closing_after_the_put_started() -> None:
        cache.close()
        order.append("closed")

    writer = threading.Thread(target=cache.put, args=(call("k"),))
    closer = threading.Thread(target=closing_after_the_put_started)
    writer.start()
    assert inside.wait(timeout=5)
    closer.start()
    closer.join(timeout=0.3)
    assert closer.is_alive()
    proceed.set()
    writer.join(timeout=5)
    closer.join(timeout=5)
    assert order == ["written", "closed"]
    assert path.read_text(encoding="utf-8") == line(call("k"))
    with pytest.raises(CallCacheError, match="closed"):
        cache.put(call("other"))
