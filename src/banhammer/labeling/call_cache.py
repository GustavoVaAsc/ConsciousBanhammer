"""The persisted call cache of the judge (D24)."""

import contextlib
import errno
import fcntl
import logging
import os
import stat
import threading
import weakref
from collections import defaultdict
from pathlib import Path

from pydantic import ValidationError

from banhammer.labeling.constants import OWNER_ONLY_MODE, PRIVATE_DIRECTORY_MODE
from banhammer.labeling.errors import CallCacheError, CallCacheMissingError
from banhammer.labeling.records import CachedCall, CallOutcome

logger = logging.getLogger(__name__)


NEWLINE = b"\n"
OPEN_FLAGS = os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_NOCTTY
OPEN_EXISTING_FLAGS = OPEN_FLAGS & ~os.O_CREAT
DIRECTORY_OPEN_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NOCTTY


def _cache_error(path: Path, action: str, error: OSError) -> CallCacheError:
    """A `CallCacheError` for an `OSError` of `action` on `path`, with the reason text only."""
    return CallCacheError(
        f"{path}: cannot {action} the call cache ({error.strerror or type(error).__name__})"
    )


class CallCache:
    """Answers of earlier judge calls, by request key, kept in a JSON Lines file.

    The file is opened once, without following a symbolic link, and every read, repair and append
    goes through that descriptor. The descriptor must be a regular file, owned by the user running
    the stage and with a single hard link, and its mode is set to 0600 on every open, so a file
    restored by `dvc pull` with a wider mode is tightened. That makes the workspace copy owner-only;
    the DVC cache and remote hold the same bytes and must stay private (H14). Before each `put`
    the file at the path must still be the one that was opened (same device and inode), so a file
    replaced, removed or swapped for a link during the run is detected before each write and the
    run stops. The file is created empty when absent, so the DVC output that persists it always
    exists. The mode of the file alone does not keep it private: DVC checks the workspace copy
    out again after a run with the default mode, so the directory is the guard (of the workspace
    copy only, not of DVC's own cache). When the cache creates its directory it creates it 0700;
    when the directory exists it must be a directory owned by the user running the stage and not
    a symbolic link (its parent folders may be links), and its mode is set to 0700 on every
    open; its parent is left alone, and the file is opened relative to the checked directory.
    The descriptor holds an exclusive advisory lock (`flock`) for the life of the cache, so a
    second writer, in this process or another, fails at once instead of interleaving or
    truncating lines; the lock is advisory, so it binds only writers that take it. `close`
    releases the descriptor and the lock (the stage calls it through `contextlib.closing`); a
    cache that is dropped without it closes it on garbage collection, and a cache whose load
    fails releases them before it raises.

    With `create` false the cache is opened only if it exists: the open call leaves out `O_CREAT`
    and no directory is made, so a missing file fails in that call itself
    (`CallCacheMissingError`) and there is no gap between a check and a creation. Everything
    else is as for a cache that creates.

    The file is append-only: each call is written and fsynced as soon as it is paid for, so a
    run that stops on the budget, a crash or a lost judge keeps everything it had. `get`, `put`,
    `cost_of`, `total_cost` and `close` may be called from several threads at once (one lock,
    held across the write), so several clients may share one cache. Only a call that was
    answered is served by `get`; an unusable reply that was paid for is kept so `cost_of`
    counts it. A key that appears twice keeps its last entry for `get`, while `cost_of` still
    counts every line.

    A hard kill can tear the last line. On load an unterminated last line is dropped (and logged
    by number) unless it is a whole call missing only its newline, and the next `put` repairs
    the file first, so a new line never glues onto the torn one; a `put` that fails part way
    through its write leaves the same torn tail, which the next `put` of the same object repairs
    the same way. The budget can be undercounted by the calls in flight when a run or a crash
    stops it: a torn tail that is dropped, or a `put` that fails before any byte lands (the file
    was replaced, the same-file check failed, the disk was full on the first write). The client
    charged those calls in memory but they were never persisted, so the next run does not count
    them; `CallCacheError` stops the run. A sequential client has one call in flight, so the
    loss is at most one call per run; Stage 1 sends the calls of one pair from up to
    `stage1.concurrency` threads (at most 32), and the Step-B labelling one pair per thread from
    `stepb_labelling.concurrency` (at most 32), so it is at most that many calls, and a kill
    of the process can lose that many times `openrouter.max_call_cost_usd` of paid calls from
    the ledger, which the prepaid credit of the key backstops. A bad line anywhere else is
    corruption and raises. The calls hold the answer in canonical form, tokens, cost and time,
    never the prompt, so the file holds no message text; its keys are unsalted hashes of the
    prompts, so it is still private data (H14). It is a persisted output of the stage that fills
    it, not a file under git.
    """

    def __init__(self, path: Path, *, create: bool = True) -> None:
        """Open `path`, creating it (and its directory) if absent and `create`, and load it.

        Raises:
            CallCacheMissingError: `create` is false and the file or its directory does not
                exist.
            CallCacheError: `path` is a symbolic link, not a regular file, owned by another user
                or has another hard link, it has no directory part or its directory is the
                filesystem root, its directory is a symbolic link, not a directory or owned by
                another user, another writer holds the file, an operating system call on the
                file or its directory fails, the file is shorter than the torn tail to repair,
                it cannot be locked or changed to 0600, or a line other than an unterminated
                last one is not a stored call; the message gives the path, the reason text or
                the line number only.
        """
        self._path = path
        self._calls: dict[str, CachedCall] = {}
        self._costs: defaultdict[tuple[str, str, str], float] = defaultdict(float)
        self._truncate_to: int | None = None
        self._missing_newline = False
        self._lock = threading.Lock()
        directory_descriptor = self._secure_directory(path, create=create)
        try:
            self._descriptor: int | None = self._open(path, directory_descriptor, create=create)
        finally:
            os.close(directory_descriptor)
        self._release = weakref.finalize(self, os.close, self._descriptor)
        try:
            self._load(self._read_all(self._descriptor))
        except BaseException:
            self._release()
            raise

    def __len__(self) -> int:
        return len(self._calls)

    def close(self) -> None:
        """Close the file; later writes fail, reads of what is loaded still work."""
        with self._lock:
            self._release()
            self._descriptor = None

    def get(self, key: str) -> CachedCall | None:
        """The answered call of `key`, if any."""
        with self._lock:
            return self._calls.get(key)

    def put(self, call: CachedCall) -> None:
        """Append `call` to the file, repairing a torn end first, and index it.

        Raises:
            CallCacheError: The cache is closed, the file at the path is no longer the one that
                was opened (it was replaced, removed or swapped for a link), it is shorter than the
                torn tail to repair, or a write failed; the message gives the path and the
                reason text only.
        """
        with self._lock:
            descriptor = self._require_open()
            try:
                self._require_same_file(descriptor)
                self._repair_end(descriptor)
                self._append_durably(descriptor, (call.model_dump_json() + "\n").encode("utf-8"))
            except OSError as error:
                raise _cache_error(self._path, "write", error) from None
            self._index(call)

    def cost_of(self, model: str, revision: str, prompt_version: str) -> float:
        """The summed cost of every stored line of this model, commit and prompt version."""
        with self._lock:
            return self._costs[model, revision, prompt_version]

    def total_cost(self) -> float:
        """The summed cost of every stored line, whatever its model, commit and prompt version."""
        with self._lock:
            return sum(self._costs.values())

    @classmethod
    def _secure_directory(cls, path: Path, *, create: bool) -> int:
        directory = path.parent
        if directory == Path():
            message = f"{path}: the call cache path must include a directory"
            raise CallCacheError(message)
        if directory == directory.parent:
            message = f"{path}: the call cache directory must not be the filesystem root"
            raise CallCacheError(message)
        if create:
            cls._create_directory(directory)
        descriptor = cls._open_directory(directory)
        try:
            cls._claim_directory(descriptor, directory)
        except BaseException:
            os.close(descriptor)
            raise
        return descriptor

    @staticmethod
    def _create_directory(directory: Path) -> None:
        try:
            directory.parent.mkdir(parents=True, exist_ok=True)
            with contextlib.suppress(FileExistsError):
                directory.mkdir(mode=PRIVATE_DIRECTORY_MODE)
        except OSError as error:
            raise _cache_error(directory, "create the directory of", error) from None

    @classmethod
    def _claim_directory(cls, descriptor: int, directory: Path) -> None:
        try:
            cls._require_own_directory(os.fstat(descriptor), directory)
            os.fchmod(descriptor, PRIVATE_DIRECTORY_MODE)
        except OSError as error:
            raise _cache_error(directory, "inspect or chmod the directory of", error) from None

    @staticmethod
    def _open_directory(directory: Path) -> int:
        try:
            return os.open(directory, DIRECTORY_OPEN_FLAGS)
        except OSError as error:
            if error.errno == errno.ENOENT:
                message = f"{directory}: the call cache directory does not exist"
                raise CallCacheMissingError(message) from None
            if error.errno not in {errno.ELOOP, errno.ENOTDIR}:
                raise _cache_error(directory, "open the directory of", error) from None
            reason = (
                "must not be a symbolic link" if directory.is_symlink() else "must be a directory"
            )
            message = f"{directory}: the call cache directory {reason}"
            raise CallCacheError(message) from None

    @staticmethod
    def _require_own_directory(status: os.stat_result, directory: Path) -> None:
        if status.st_uid != os.geteuid():
            message = (
                f"{directory}: the call cache directory must be owned by the user running "
                "the stage, not another user"
            )
            raise CallCacheError(message)

    @classmethod
    def _open(cls, path: Path, directory_descriptor: int, *, create: bool) -> int:
        flags = OPEN_FLAGS if create else OPEN_EXISTING_FLAGS
        try:
            descriptor = os.open(path.name, flags, OWNER_ONLY_MODE, dir_fd=directory_descriptor)
        except OSError as error:
            if error.errno == errno.ENOENT:
                message = f"{path}: the call cache does not exist"
                raise CallCacheMissingError(message) from None
            if error.errno == errno.ELOOP:
                message = f"{path}: the call cache must not be a symbolic link"
                raise CallCacheError(message) from None
            if error.errno == errno.EISDIR:
                message = f"{path}: the call cache must be a regular file"
                raise CallCacheError(message) from None
            raise _cache_error(path, "open", error) from None
        try:
            cls._claim(descriptor, path)
        except BaseException:
            os.close(descriptor)
            raise
        return descriptor

    @classmethod
    def _claim(cls, descriptor: int, path: Path) -> None:
        try:
            status = os.fstat(descriptor)
        except OSError as error:
            raise _cache_error(path, "inspect", error) from None
        cls._require_own_single_regular_file(status, path)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.fchmod(descriptor, OWNER_ONLY_MODE)
        except BlockingIOError:
            message = f"{path}: the call cache is in use by another process or cache"
            raise CallCacheError(message) from None
        except OSError as error:
            raise _cache_error(path, "lock or chmod", error) from None

    @staticmethod
    def _require_own_single_regular_file(status: os.stat_result, path: Path) -> None:
        if not stat.S_ISREG(status.st_mode):
            reason = "must be a regular file"
        elif status.st_uid != os.geteuid():
            reason = "must be owned by the user running the stage, not another user"
        elif status.st_nlink != 1:
            reason = "must not have another hard link"
        else:
            return
        message = f"{path}: the call cache {reason}"
        raise CallCacheError(message)

    def _require_same_file(self, descriptor: int) -> None:
        message = f"{self._path}: the call cache was replaced during the run"
        try:
            at_path = self._path.lstat()
        except OSError:
            raise CallCacheError(message) from None
        opened = os.fstat(descriptor)
        if (at_path.st_dev, at_path.st_ino) != (opened.st_dev, opened.st_ino):
            raise CallCacheError(message)

    def _read_all(self, descriptor: int) -> bytes:
        try:
            return os.pread(descriptor, os.fstat(descriptor).st_size, 0)
        except OSError as error:
            raise _cache_error(self._path, "read", error) from None

    @staticmethod
    def _append(descriptor: int, data: bytes) -> None:
        view = memoryview(data)
        while view:
            view = view[os.write(descriptor, view) :]

    def _append_durably(self, descriptor: int, data: bytes) -> None:
        end = os.fstat(descriptor).st_size
        try:
            self._append(descriptor, data)
            os.fsync(descriptor)
        except OSError:
            self._truncate_to = end
            raise

    def _require_open(self) -> int:
        if self._descriptor is None:
            message = f"{self._path}: the call cache is closed"
            raise CallCacheError(message)
        return self._descriptor

    def _index(self, call: CachedCall) -> None:
        self._costs[call.model, call.revision, call.prompt_version] += call.cost
        if call.outcome is CallOutcome.ANSWERED:
            self._calls[call.key] = call

    def _load(self, data: bytes) -> None:
        lines = data.split(NEWLINE)
        last = lines.pop()
        for number, line in enumerate(lines, start=1):
            self._index(self._parse(line, number))
        if not last:
            return
        number = len(lines) + 1
        try:
            self._index(self._parse(last, number))
        except CallCacheError:
            logger.warning("%s: dropped the unterminated last line %d", self._path, number)
            self._truncate_to = len(data) - len(last)
        else:
            self._missing_newline = True

    def _parse(self, line: bytes, number: int) -> CachedCall:
        try:
            return CachedCall.model_validate_json(line)
        except ValidationError:
            message = f"{self._path}: line {number} is not a stored judge call"
            raise CallCacheError(message) from None

    def _repair_end(self, descriptor: int) -> None:
        if self._truncate_to is not None:
            if os.fstat(descriptor).st_size < self._truncate_to:
                message = f"{self._path}: the call cache is shorter than it was loaded"
                raise CallCacheError(message)
            os.ftruncate(descriptor, self._truncate_to)
            self._truncate_to = None
        elif self._missing_newline:
            self._append(descriptor, NEWLINE)
            self._missing_newline = False
