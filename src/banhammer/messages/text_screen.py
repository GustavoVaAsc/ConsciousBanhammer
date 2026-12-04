"""The CPU-bound screening of texts, in the calling process or over a pool of processes (D44).

The screening is the minors guard and the pattern signals of mining (lexicon, threat, PII, scam),
all Python `re` over folded views of a text, which Polars' regex engine cannot run (no lookaround)
and a GPU cannot either. `TextScreen` cuts the texts into batches of `SCREEN_BATCH_TEXTS` and
hands them to worker processes in order, so what it returns is what one process would return for
the whole list: the flags and the scores of a text depend on that text alone.

The workers are started with the `spawn` method, never forked, because the calling process may
already hold torch or CUDA. The `ScreenKit` goes to a worker with each batch; the compiled
patterns are module-level, so a worker compiles them once, when it imports this package.
"""

import logging
import multiprocessing
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Self

import numpy as np
from numpy.typing import NDArray

from banhammer.messages.constants import SCREEN_BATCH_TEXTS, Signal
from banhammer.messages.errors import ScreeningError
from banhammer.messages.mining_signals import MiningSignal, MinorSexualGuard, TextBatch

logger = logging.getLogger(__name__)

SPAWN = "spawn"


@dataclass(frozen=True)
class ScreenedTexts:
    """What the screening found in a list of texts.

    `flagged` has one entry for each text, True where the minors guard flags it. `scores` holds,
    for each pattern signal, one score for each text the guard did not flag, in their order.
    """

    flagged: NDArray[np.bool_]
    scores: Mapping[Signal, NDArray[np.float32]]

    @classmethod
    def join(cls, parts: Sequence[Self]) -> Self:
        """The result for the texts of `parts` taken one after the other; `parts` is not empty."""
        names = parts[0].scores
        return cls(
            np.concatenate([part.flagged for part in parts]),
            {name: np.concatenate([part.scores[name] for part in parts]) for name in names},
        )


class ScreenKit:
    """What a process needs to screen texts: the minors guard and the pattern signals it scores.

    The signals are the ones whose score depends on the folded text alone, so a worker can score
    them without a model.
    """

    def __init__(self, signals: Sequence[MiningSignal]) -> None:
        """Screen with the minors guard, then score the unflagged texts with `signals`."""
        self._guard = MinorSexualGuard()
        self._signals = tuple(signals)

    @property
    def signal_names(self) -> tuple[Signal, ...]:
        """The signals this kit scores, in the order it was given them."""
        return tuple(signal.name for signal in self._signals)

    def flags(self, texts: Sequence[str]) -> NDArray[np.bool_]:
        """True for each of `texts` that the minors guard flags."""
        return self._guard.flags(texts)

    def screen(self, texts: Sequence[str]) -> ScreenedTexts:
        """Flag `texts`, then score the texts that are not flagged with every signal."""
        flagged = self._guard.flags(texts)
        kept = TextBatch.of(text for text, drop in zip(texts, flagged, strict=True) if not drop)
        return ScreenedTexts(flagged, {signal.name: signal.score(kept) for signal in self._signals})


@contextmanager
def _counts_only(texts: int) -> Iterator[None]:
    """Turn any error of a worker into one that names its type and the batch size, never a text.

    An exception crosses the process boundary with its arguments and its formatted traceback,
    and an argument such as a `UnicodeEncodeError`'s holds the text it failed on.
    """
    try:
        yield
    # D44: the error of a worker may quote the text it failed on, so only its type crosses
    except Exception as error:  # noqa: BLE001
        message = f"a screening worker failed with {type(error).__name__} on {texts} texts"
        raise ScreeningError(message) from None


def _flag_in_worker(kit: ScreenKit, texts: list[str]) -> NDArray[np.bool_]:
    with _counts_only(len(texts)):
        return kit.flags(texts)


def _screen_in_worker(kit: ScreenKit, texts: list[str]) -> ScreenedTexts:
    with _counts_only(len(texts)):
        return kit.screen(texts)


class TextScreen:
    """Screens lists of texts with the minors guard and the pattern signals, in parallel.

    With `workers` of 0 or 1, or a list of at most `SCREEN_BATCH_TEXTS` texts, the screening runs
    in the calling process and no worker is started. Otherwise the batches go to a pool of
    at most `workers` processes, never more than the list has batches (a later, longer list
    replaces a smaller pool), started on first use and stopped by `close`, which a dead worker
    also calls. The result is the same either way, byte for byte and in the same order.
    """

    def __init__(self, workers: int, signals: Sequence[MiningSignal] = ()) -> None:
        """Screen with `workers` processes; `screen` also scores `signals`, which must pickle."""
        self._workers = workers
        self._kit = ScreenKit(signals)
        self._executor: ProcessPoolExecutor | None = None
        self._pool_size = 0

    @property
    def signal_names(self) -> tuple[Signal, ...]:
        """The pattern signals `screen` scores."""
        return self._kit.signal_names

    def flags(self, texts: Sequence[str]) -> NDArray[np.bool_]:
        """True for each of `texts` that the minors guard flags.

        Raises:
            ScreeningError: A worker failed or died; the message has the exception type and the
                batch size only.
        """
        return np.concatenate(self._map(_flag_in_worker, self._kit.flags, texts))

    def screen(self, texts: Sequence[str]) -> ScreenedTexts:
        """Flag `texts` and score the unflagged ones with the pattern signals.

        Raises:
            ScreeningError: A worker failed or died; the message has the exception type and the
                batch size only.
        """
        return ScreenedTexts.join(self._map(_screen_in_worker, self._kit.screen, texts))

    def close(self) -> None:
        """Stop the worker processes, if any were started; the screen can be used again."""
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None

    def _map[ResultT](
        self,
        remote: Callable[[ScreenKit, list[str]], ResultT],
        local: Callable[[Sequence[str]], ResultT],
        texts: Sequence[str],
    ) -> list[ResultT]:
        starts = range(0, len(texts), SCREEN_BATCH_TEXTS)
        batches = [list(texts[start : start + SCREEN_BATCH_TEXTS]) for start in starts] or [[]]
        if self._workers <= 1 or len(batches) == 1:
            return [local(batch) for batch in batches]
        try:
            return list(self._pool(len(batches)).map(partial(remote, self._kit), batches))
        except BrokenProcessPool as error:
            self.close()
            message = f"a screening worker died on a list of {len(texts)} texts"
            raise ScreeningError(message) from error

    def _pool(self, batches: int) -> ProcessPoolExecutor:
        size = min(self._workers, batches)
        if self._executor is not None and self._pool_size < size:
            self.close()
        if self._executor is None:
            logger.info("screening: starting %d worker processes", size)
            self._pool_size = size
            self._executor = ProcessPoolExecutor(
                max_workers=size, mp_context=multiprocessing.get_context(SPAWN)
            )
        return self._executor
