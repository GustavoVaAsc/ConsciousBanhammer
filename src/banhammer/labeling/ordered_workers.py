"""Runs one function over many items from several threads and gives the results in item order."""

import logging
import threading
from collections import Counter, deque
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from itertools import islice

from banhammer.labeling.errors import WorkSkippedError

logger = logging.getLogger(__name__)


class OrderedWorkers:
    """Maps a function over items from up to `concurrency` threads, results in the order of items.

    The items start in order, and never more than `concurrency` ahead of the consumer: item
    `i + concurrency` is submitted only after the consumer has taken the result of item `i`, so a
    slow item at the head of the line holds the others back instead of letting a whole run start
    behind it, and what a stop leaves in flight is at most `concurrency` items. The results are
    given in item order whatever the order the calls finish in.

    When a call raises, no item that has not started is started, the calls in flight run to the
    end (what they paid for is already stored by their own code), and the failure of the first
    failed item in item order is raised from the iterator once the results before it have been
    given, as a serial loop would raise it. A worker that picks up an item after a later one
    failed leaves it unstarted, and the iterator then waits for the rest of the window and
    raises the lowest failure, never the skip. Closing the iterator early, as a caller does that
    stops on a result, does the same: nothing new starts, the calls in flight finish, and only
    then does `close` return, so the caller can close what the calls use right after. The
    failures not raised, which after a close are all of them, are logged by class and count,
    never by message.

    `HitDetector` fans the calls of one pair out the same way but gathers every failure to pick
    the most serious; the two are expected to differ, so they do not share this class.
    """

    def __init__(self, concurrency: int) -> None:
        """Take the number of threads, at least 1."""
        self._concurrency = concurrency

    def map[ItemT, ResultT](
        self, function: Callable[[ItemT], ResultT], items: Sequence[ItemT]
    ) -> Generator[ResultT, None, None]:
        """The results of `function` over `items`, in item order, as they become ready.

        A generator, so `close` (or `contextlib.closing`) stops it early as described above.

        Raises:
            Exception: Whatever the first failed item raised, when the iterator reaches it.
        """
        stopped = threading.Event()
        failures: dict[int, BaseException] = {}
        raised: set[int] = set()
        lock = threading.Lock()

        def guarded(index: int, item: ItemT) -> ResultT:
            if stopped.is_set():
                message = "the item was not started: an earlier one failed or the run was closed"
                raise WorkSkippedError(message)
            try:
                return function(item)
            except BaseException as failure:
                with lock:
                    failures[index] = failure
                stopped.set()
                raise

        def result_of(index: int, future: Future[ResultT], rest: list[Future[ResultT]]) -> ResultT:
            try:
                return future.result()
            except WorkSkippedError:
                wait(rest)
                with lock:
                    if not failures:
                        raise
                    first = min(failures)
                    raised.add(first)
                    failure = failures[first]
                raise failure from None
            except BaseException:
                with lock:
                    raised.add(index)
                raise

        try:
            with ThreadPoolExecutor(max_workers=self._concurrency) as pool:
                source = enumerate(items)
                window: deque[tuple[int, Future[ResultT]]] = deque(
                    (index, pool.submit(guarded, index, item))
                    for index, item in islice(source, self._concurrency)
                )
                try:
                    while window:
                        index, head = window.popleft()
                        result = result_of(index, head, [future for _, future in window])
                        window.extend(
                            (index, pool.submit(guarded, index, item))
                            for index, item in islice(source, 1)
                        )
                        yield result
                finally:
                    stopped.set()
        finally:
            _log_the_failures_not_raised(failures, raised)


def _log_the_failures_not_raised(failures: dict[int, BaseException], raised: set[int]) -> None:
    others = [failure for index, failure in sorted(failures.items()) if index not in raised]
    if not others:
        return
    classes = dict(Counter(type(failure).__name__ for failure in others))
    if raised:
        logger.warning("%d other items failed after the first failure: %s", len(others), classes)
    else:
        logger.warning("%d items failed while the run was closed: %s", len(others), classes)
