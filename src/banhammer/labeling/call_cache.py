"""The persisted call cache of the judge (D24)."""

import errno
import logging
import os
import weakref
from collections import defaultdict
from pathlib import Path

from pydantic import ValidationError

from banhammer.labeling.errors import CallCacheError
from banhammer.labeling.records import CachedCall, CallOutcome

logger = logging.getLogger(__name__)

NEWLINE = b"\n"
OWNER_ONLY_MODE = 0o600
OPEN_FLAGS = os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW


class CallCache:
    """Answers of earlier judge calls, by request key, kept in a JSON Lines file.

    The file is opened once, without following a symbolic link and readable by its owner only,
    and every read, repair and append goes through that descriptor, so the file cannot be swapped
    for a link between the check and the use. It is created empty when absent, so the DVC output
    that persists it always exists. `close` releases the descriptor (the stage calls it through
    `contextlib.closing`); a cache that is dropped without it closes it on garbage collection.

    The file is append-only: each call is written and fsynced as soon as it is paid for, so a
    run that stops on the budget, a crash or a lost judge keeps everything it had. Only a call
    that was answered is served by `get`; an unusable reply that was paid for is kept so
    `cost_of` counts it. A key that appears twice keeps its last entry for `get`, while
    `cost_of` still counts every line.

    A hard kill can tear the last line. On load an unterminated last line is dropped (and logged
    by number) unless it is a whole call missing only its newline, and the next `put` repairs
    the file first, so a new line never glues onto the torn one. Dropping a torn tail can
    undercount the budget by one call per crash. A bad line anywhere else is corruption and
    raises. The calls hold the answer in canonical form, tokens, cost and time, never the prompt,
    so the file holds no message text; its keys are unsalted hashes of the prompts, so it is
    still private data (H14). It is a persisted output of the stage that fills it, not a file
    under git.
    """

    def __init__(self, path: Path) -> None:
        """Open `path`, creating it (and its directory) if it does not exist, and load it.

        Raises:
            CallCacheError: `path` is a symbolic link, or a line other than an unterminated
                last one is not a stored call; the message gives its number only.
        """
        self._path = path
        self._calls: dict[str, CachedCall] = {}
        self._costs: defaultdict[tuple[str, str, str], float] = defaultdict(float)
        self._truncate_to: int | None = None
        self._missing_newline = False
        path.parent.mkdir(parents=True, exist_ok=True)
        self._descriptor: int | None = self._open(path)
        self._release = weakref.finalize(self, os.close, self._descriptor)
        self._load(self._read_all(self._descriptor))

    def __len__(self) -> int:
        return len(self._calls)

    def close(self) -> None:
        """Close the file; later writes fail, reads of what is loaded still work."""
        self._release()
        self._descriptor = None

    def get(self, key: str) -> CachedCall | None:
        """The answered call of `key`, if any."""
        return self._calls.get(key)

    def put(self, call: CachedCall) -> None:
        """Append `call` to the file, repairing a torn end first, and index it.

        Raises:
            CallCacheError: The cache is closed.
        """
        descriptor = self._require_open()
        self._repair_end(descriptor)
        self._append(descriptor, (call.model_dump_json() + "\n").encode("utf-8"))
        os.fsync(descriptor)
        self._index(call)

    def cost_of(self, model: str, revision: str, prompt_version: str) -> float:
        """The summed cost of every stored line of this model, commit and prompt version."""
        return self._costs[model, revision, prompt_version]

    @staticmethod
    def _open(path: Path) -> int:
        try:
            return os.open(path, OPEN_FLAGS, OWNER_ONLY_MODE)
        except OSError as error:
            if error.errno == errno.ELOOP:
                message = f"{path}: the call cache must not be a symbolic link"
                raise CallCacheError(message) from None
            raise

    @staticmethod
    def _read_all(descriptor: int) -> bytes:
        return os.pread(descriptor, os.fstat(descriptor).st_size, 0)

    @staticmethod
    def _append(descriptor: int, data: bytes) -> None:
        view = memoryview(data)
        while view:
            view = view[os.write(descriptor, view) :]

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
            os.ftruncate(descriptor, self._truncate_to)
            self._truncate_to = None
        elif self._missing_newline:
            self._append(descriptor, NEWLINE)
            self._missing_newline = False
