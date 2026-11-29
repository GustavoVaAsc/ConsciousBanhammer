"""Stratified window sampling of the message pool (proposal 4.6)."""

import logging
import math
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass

import numpy as np
import polars as pl

from banhammer.messages.constants import Column, DropReason
from banhammer.messages.errors import SamplingError
from banhammer.messages.language import LanguageFilter
from banhammer.messages.settings import SamplingSettings

logger = logging.getLogger(__name__)

WINDOW = "_window"
WINDOW_SIZE = "_window_size"
RANK = "_rank"
CHANNEL_SIZE = "_channel_size"
REQUIRED_COLUMNS = (Column.MESSAGE_ID, Column.CHANNEL_ID, Column.TIMESTAMP, Column.TEXT)


@dataclass(frozen=True)
class SampleResult:
    """The sampled messages and the counts the manifest records.

    `sampled` holds the kept messages with the language columns and a `stratum` column, ordered
    by channel, time and message id. `eligible_per_stratum` counts the candidate messages of
    each stratum, `sampled_per_stratum` the sampled ones. `quota_per_language` is the number of
    messages each language was allowed and `overshoot_per_language` how far above it a language
    ended up. A language never exceeds its quota plus its allowance (see
    `SamplingSettings.language_allowances`) and falls short of its quota only when the pool
    cannot fill it or the examination limit stops a stratum. `examined_in_drawn_windows` is the
    number of messages language identification looked at, every message of every drawn window
    including those of windows left out because they did not fit a language quota, and
    `dropped_in_drawn_windows` how many of them it dropped, by reason. `examined_cap_hit` says
    that a stratum stopped on its share of the examination limit
    (`SamplingSettings.max_examined`) while a language was still open.
    """

    sampled: pl.DataFrame
    eligible_per_stratum: Mapping[int, int]
    sampled_per_stratum: Mapping[int, int]
    quota_per_language: Mapping[str, int]
    overshoot_per_language: Mapping[str, int]
    examined_in_drawn_windows: int
    examined_cap_hit: bool
    dropped_in_drawn_windows: Mapping[DropReason, int]


@dataclass(frozen=True)
class _Share:
    """What one stratum may take of each language, overshoot by, and examine."""

    quotas: Mapping[str, int]
    allowances: Mapping[str, int]
    examined: int


@dataclass(frozen=True)
class _Fill:
    kept: list[pl.DataFrame]
    examined: int
    dropped: Counter[DropReason]
    taken: Mapping[str, int]
    cap_hit: bool


class _Reserve:
    """What is left of the quotas, the allowances and the examination limit between strata.

    Each stratum is offered an equal share of what is left, so what a stratum leaves unspent
    (a language it lacks, an allowance it did not need, examinations it did not make) passes to
    the larger strata still to come. The last stratum is offered everything that is left.

    The allowance is charged only for messages beyond the language's whole quota. A stratum
    that goes past its own share of a quota uses its slice of the allowance while it does so,
    but the slice is given back when the later strata absorb the difference, because what is
    left of the allowance is the allowance minus what the sample so far holds above the quota.
    """

    def __init__(self, settings: SamplingSettings) -> None:
        self._quotas = settings.language_quotas()
        self._allowances = settings.language_allowances()
        self._examined = settings.max_examined()
        self._taken = dict.fromkeys(self._quotas, 0)

    def share(self, strata_left: int) -> _Share:
        return _Share(
            {
                language: max(0, quota - self._taken[language]) // strata_left
                for language, quota in self._quotas.items()
            },
            {
                language: (allowance - self._overshoot(language)) // strata_left
                for language, allowance in self._allowances.items()
            },
            self._examined // strata_left,
        )

    def spend(self, fill: _Fill) -> None:
        for language, count in fill.taken.items():
            self._taken[language] += count
        self._examined -= fill.examined

    def _overshoot(self, language: str) -> int:
        return max(0, self._taken[language] - self._quotas[language])


class _Budget:
    """What a stratum may still take of each language, and how far over its share it may go.

    A language is open while some of its share is left and full after that. A window is
    admitted whole or not at all, when at least one language in it is open (a window of full
    languages only would add nothing the quotas ask for) and each language in it stays within
    what is left of the stratum's slice of the allowance, counting the messages beyond its
    share. A window that does not fit is skipped and the next one tried; no language is shut
    out for good, so a window with a stray message of a full language is no longer a reason to
    starve the other. The stratum is exhausted when no language is open.

    Measuring the messages beyond the share, not beyond the whole quota left, keeps a stray
    message of a full language from taking the share of the later strata for free; whether it
    counts as overshoot of the sample is settled by `_Reserve` afterwards.

    Closing a language when its remaining share is smaller than the smallest window still
    undrawn is not needed here: with an allowance of a window or more every window fits while a
    language is open, and with less the search for a window that fits is bounded by the
    stratum's share of the examination limit.
    """

    def __init__(self, share: _Share) -> None:
        self._remaining = dict(share.quotas)
        self._allowances = dict(share.allowances)
        self._taken = dict.fromkeys(share.quotas, 0)

    @property
    def exhausted(self) -> bool:
        return all(left <= 0 for left in self._remaining.values())

    @property
    def taken(self) -> Mapping[str, int]:
        return self._taken

    def admit(self, window: Mapping[str, int]) -> bool:
        if not any(self._remaining[language] > 0 for language in window):
            return False
        beyond = {
            language: max(0, count - self._remaining[language])
            for language, count in window.items()
        }
        if any(over > self._allowances[language] for language, over in beyond.items()):
            return False
        for language, count in window.items():
            self._remaining[language] = max(0, self._remaining[language] - count)
            self._allowances[language] -= beyond[language]
            self._taken[language] += count
        return True


class ChannelSampler:
    """Draws a capped sample of whole message windows, stratified by channel size.

    Design:

    1. The candidates are the non-blank messages by humans (the caller drops blank and bot
       messages first, so they are never sampled). Per channel they are ordered by time and cut
       into windows of `window_size` consecutive candidates. Windows are cut before language
       identification, so the language and length filters never shift a window boundary and a
       window is a stretch of the actual conversation, reply chains included.
    2. Channels are ranked by their number of candidates and cut into `strata` groups of
       (nearly) equal channel count, the deciles of channel size when `strata` is 10.
    3. The cap counts kept messages, the ones that pass language identification, and is split
       into a quota per language (`language_share`) on the identified language of each
       message; a mixed message counts for its top language and the server's locale is not
       used. Strata are served from the smallest, each with an equal share of what is left of
       each language's quota, of its allowance and of the examination limit (`_Reserve`), so
       what a small stratum cannot fill passes on to the larger ones, language by language.
    4. Within a stratum, windows are drawn in random order and the messages of the drawn windows
       go through language identification in batches that double in size. A window is taken
       whole, with whatever of it is kept, while one of its languages still has room (`_Budget`)
       and the others stay within their allowance (`quota_tolerance` of the quota, over the
       whole sample); a window that does not fit is skipped. So a language never ends above its
       quota plus its allowance, and falls short of its quota only when the pool lacks the
       messages or the examination limit stops the stratum. A language the pool cannot fill is
       not made up with the other one: the shortfall is logged with counts and recorded in the
       manifest.
    5. Identification looks at no more than `max_examined_factor * max_messages` messages in
       total, whatever the pool. The limit is shared out among the strata like the quotas, not
       held as one global counter, so a stratum short of one language cannot use it all up
       before the larger strata are served; the shares add up to the global limit. The limit is
       checked before each batch and the batch is cut to the windows that still fit, so it is
       never exceeded. A stratum that stops there is logged and the result says so
       (`examined_cap_hit`); what it did not fill is a shortfall as above.

    Residual cost: the window table (one row per window) is held in memory, and the candidate
    frame is scanned and sorted once for it and again, restricted to the batch's channels, for
    every batch; a very large pool pays for those scans.

    The sampler looks only at channel, time, message id and text (through the language filter),
    never at duplicate groups. Duplicate groups are formed afterwards, on the sample.
    A message whose parent was dropped (bot, other language, outside the drawn windows) keeps
    its parent id but has no context in the output.
    """

    def __init__(
        self, settings: SamplingSettings, rng: np.random.Generator, language: LanguageFilter
    ) -> None:
        """Take the settings, a generator from `Seeder.numpy_generator` and the language filter."""
        self._settings = settings
        self._rng = rng
        self._language = language

    def sample(self, candidates: pl.LazyFrame) -> SampleResult:
        """Sample `candidates`, which needs `message_id`, `channel_id`, `timestamp` and `text`.

        Raises:
            SamplingError: A needed column is missing.
        """
        _require_columns(candidates.collect_schema().names())
        windows = self._windows(candidates)
        eligible = _totals(windows)
        reserve = _Reserve(self._settings)
        fills: list[tuple[int, _Fill]] = []
        ordered = sorted(eligible, key=lambda stratum: (eligible[stratum], stratum))
        for served, stratum in enumerate(ordered):
            share = reserve.share(len(ordered) - served)
            stratum_windows = windows.filter(pl.col(Column.STRATUM) == stratum)
            fill = self._fill(candidates, stratum_windows, share)
            if fill.cap_hit:
                logger.warning(
                    "stratum %d stopped at its examination limit of %d messages (%d examined)",
                    stratum,
                    share.examined,
                    fill.examined,
                )
            reserve.spend(fill)
            fills.append((stratum, fill))
        return self._result(candidates, eligible, fills)

    def _result(
        self,
        candidates: pl.LazyFrame,
        eligible: dict[int, int],
        fills: list[tuple[int, _Fill]],
    ) -> SampleResult:
        empty = self._language.annotate(candidates.head(0).collect()).kept
        frames = [
            frame.drop(WINDOW, RANK).with_columns(pl.lit(stratum, pl.Int64).alias(Column.STRATUM))
            for stratum, fill in fills
            for frame in fill.kept
        ]
        sampled = pl.concat(
            [empty.with_columns(pl.lit(None, pl.Int64).alias(Column.STRATUM)), *frames]
        ).sort(Column.CHANNEL_ID, Column.TIMESTAMP, Column.MESSAGE_ID)
        counts = dict(sampled.group_by(Column.STRATUM).len().iter_rows())
        quotas = self._settings.language_quotas()
        per_language = dict(sampled.group_by(Column.LANGUAGE).len().iter_rows())
        self._report_shortfalls(per_language, quotas)
        dropped: Counter[DropReason] = sum((fill.dropped for _, fill in fills), Counter())
        return SampleResult(
            sampled,
            eligible,
            {stratum: counts.get(stratum, 0) for stratum in eligible},
            quotas,
            {
                language: max(0, per_language.get(language, 0) - quota)
                for language, quota in quotas.items()
            },
            sum(fill.examined for _, fill in fills),
            any(fill.cap_hit for _, fill in fills),
            {reason: dropped[reason] for reason in DropReason},
        )

    def _windows(self, candidates: pl.LazyFrame) -> pl.DataFrame:
        numbered = self._numbered(
            candidates.select(Column.MESSAGE_ID, Column.CHANNEL_ID, Column.TIMESTAMP)
        )
        windows = (
            numbered.group_by(Column.CHANNEL_ID, WINDOW, maintain_order=True)
            .agg(pl.len().alias(WINDOW_SIZE))
            .collect()
        )
        sizes = (
            windows.group_by(Column.CHANNEL_ID)
            .agg(pl.col(WINDOW_SIZE).sum().alias(CHANNEL_SIZE))
            .sort(CHANNEL_SIZE, Column.CHANNEL_ID)
        )
        strata = sizes.select(
            Column.CHANNEL_ID,
            (pl.int_range(pl.len()) * self._settings.strata // pl.len()).alias(Column.STRATUM),
        )
        return windows.join(strata, on=Column.CHANNEL_ID, maintain_order="left")

    def _numbered(self, messages: pl.LazyFrame) -> pl.LazyFrame:
        return messages.sort(Column.CHANNEL_ID, Column.TIMESTAMP, Column.MESSAGE_ID).with_columns(
            (pl.int_range(pl.len()).over(Column.CHANNEL_ID) // self._settings.window_size).alias(
                WINDOW
            )
        )

    def _fill(self, candidates: pl.LazyFrame, windows: pl.DataFrame, share: _Share) -> _Fill:
        shuffled = windows[self._rng.permutation(windows.height)].with_row_index(RANK)
        budget = _Budget(share)
        kept: list[pl.DataFrame] = []
        examined = 0
        dropped: Counter[DropReason] = Counter()
        cap_hit = False
        first = math.ceil(sum(share.quotas.values()) / self._settings.window_size)
        for batch in _batches(shuffled, first):
            if budget.exhausted:
                break
            fitting = batch.filter(pl.col(WINDOW_SIZE).cum_sum() <= share.examined - examined)
            trimmed = fitting.height < batch.height
            if fitting.is_empty():
                cap_hit = True
                break
            fetched = self._fetch(candidates, fitting)
            result = self._language.annotate(fetched)
            examined += fetched.height
            dropped.update(result.dropped)
            counts = _language_counts(result.kept)
            taken = [rank for rank in fitting[RANK].to_list() if budget.admit(counts[rank])]
            kept.append(result.kept.filter(pl.col(RANK).is_in(taken)))
            if trimmed:
                cap_hit = not budget.exhausted
                break
        return _Fill(kept, examined, dropped, budget.taken, cap_hit)

    def _report_shortfalls(
        self, per_language: Mapping[str, int], quotas: Mapping[str, int]
    ) -> None:
        for language, quota in quotas.items():
            count = per_language.get(language, 0)
            if count < quota:
                level = (
                    logging.WARNING if quota - count > self._settings.window_size else logging.INFO
                )
                logger.log(
                    level,
                    "language %s sampled %d of its quota of %d messages",
                    language,
                    count,
                    quota,
                )

    def _fetch(self, candidates: pl.LazyFrame, batch: pl.DataFrame) -> pl.DataFrame:
        channels = batch.select(Column.CHANNEL_ID).unique().lazy()
        of_batch = candidates.join(channels, on=Column.CHANNEL_ID, how="semi")
        keys = batch.select(Column.CHANNEL_ID, WINDOW, RANK).lazy()
        return self._numbered(of_batch).join(keys, on=[Column.CHANNEL_ID, WINDOW]).collect()


def _batches(shuffled: pl.DataFrame, first: int) -> Iterator[pl.DataFrame]:
    start, size = 0, max(first, 1)
    while start < shuffled.height:
        yield shuffled.slice(start, size)
        start, size = start + size, size * 2


def _language_counts(kept: pl.DataFrame) -> defaultdict[int, dict[str, int]]:
    counts: defaultdict[int, dict[str, int]] = defaultdict(dict)
    for rank, language, count in kept.group_by(RANK, Column.LANGUAGE).len().iter_rows():
        counts[rank][language] = count
    return counts


def _require_columns(present: list[str]) -> None:
    missing = [column.value for column in REQUIRED_COLUMNS if column not in present]
    if missing:
        message = f"the frame to sample lacks the columns: {', '.join(missing)}"
        raise SamplingError(message)


def _totals(windows: pl.DataFrame) -> dict[int, int]:
    totals = windows.group_by(Column.STRATUM).agg(pl.col(WINDOW_SIZE).sum())
    return dict(totals.iter_rows())
