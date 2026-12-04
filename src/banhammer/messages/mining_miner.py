"""The scoring of a chunk of raw messages by the six signals, and the tier each one falls in."""

from collections.abc import Sequence
from dataclasses import dataclass

import polars as pl

from banhammer.messages.constants import (
    SCAM_CONFIRMED_SCORE,
    Column,
    MiningColumn,
    Signal,
    Tier,
)
from banhammer.messages.errors import MiningError, MinorContentError
from banhammer.messages.language import LanguageFilter
from banhammer.messages.mining_records import ChunkStats, StratumLanguageCount
from banhammer.messages.mining_settings import TierSettings
from banhammer.messages.mining_signals import (
    MiningSignal,
    MinorSexualGuard,
    TextBatch,
)

CANDIDATE_COLUMNS = (Column.MESSAGE_ID, Column.CHANNEL_ID, Column.LANGUAGE, Column.STRATUM)


@dataclass(frozen=True)
class MinedChunk:
    """What the miner found in one chunk.

    `candidates` holds the English and Spanish messages of a tier other than `none`, with their
    stratum, language, one score column for each signal and the tier. `stats` has the counts:
    the messages seen, scored and dropped by the minors guard, and the eligible messages per
    stratum and language.
    """

    candidates: pl.DataFrame
    stats: ChunkStats


class TierRule:
    """Puts a message in a tier from its signal scores, the most severe tier that applies."""

    def __init__(self, settings: TierSettings) -> None:
        """Cut the tiers at the thresholds of `settings`."""
        self._settings = settings

    def expression(self) -> pl.Expr:
        """A Polars expression over the signal columns: the tier name of each row."""
        settings = self._settings
        critical = (
            (pl.col(Signal.THREAT) > 0)
            | (pl.col(Signal.PII) > 0)
            | (pl.col(Signal.SCAM) >= SCAM_CONFIRMED_SCORE)
        )
        strong = (pl.col(Signal.TOXICITY) >= settings.toxicity_strong) | (
            pl.col(Signal.NEIGHBOUR) >= settings.neighbour_min_cosine
        )
        weak = (
            (pl.col(Signal.TOXICITY) >= settings.toxicity_weak)
            | (pl.col(Signal.LEXICON) > 0)
            | (pl.col(Signal.SCAM) > 0)
        )
        return (
            pl.when(critical)
            .then(pl.lit(Tier.CRITICAL.value))
            .when(strong)
            .then(pl.lit(Tier.STRONG.value))
            .when(weak)
            .then(pl.lit(Tier.WEAK.value))
            .otherwise(pl.lit(Tier.NONE.value))
            .alias(MiningColumn.TIER)
        )


class MessageMiner:
    """Identifies the language of messages, scores them with every signal and tiers them.

    A message the language identification drops can never be in the pool and is not scored. A
    message the minors guard flags is dropped before any signal sees it, and counted. The signals
    see each text folded once (`TextBatch`).
    """

    def __init__(
        self,
        signals: Sequence[MiningSignal],
        guard: MinorSexualGuard,
        tiers: TierRule,
        language: LanguageFilter,
    ) -> None:
        """Run `signals` (one for each `Signal`) behind `guard`, tier with `tiers`.

        `language` is the pool's own identification, so a message gets the language the pool
        would give it.

        Raises:
            MiningError: `signals` is not exactly one signal of each kind.
        """
        names = sorted(signal.name for signal in signals)
        if names != sorted(Signal):
            message = f"the miner needs one of each signal, got {names}"
            raise MiningError(message)
        self._signals = tuple(signals)
        self._guard = guard
        self._tiers = tiers
        self._language = language

    def refuse_flagged(self, texts: pl.Series) -> None:
        """Check the texts about to be written against the guard once more.

        Raises:
            MinorContentError: any text is flagged; the message has the count only.
        """
        flagged = int(self._guard.flags(texts.to_list()).sum())
        if flagged:
            message = (
                f"{flagged} of the {texts.len()} selected messages are flagged by the minors "
                "guard: the checkpoints were made with an older guard"
            )
            raise MinorContentError(message)

    def mine(self, index: int, chunk: pl.DataFrame) -> MinedChunk:
        """Score `chunk`, which has `message_id`, `channel_id`, `text` and `stratum`."""
        identified = self._language.annotate(chunk).kept
        excluded = self._guard.flags(identified[Column.TEXT].to_list())
        kept = identified.filter(~pl.Series(excluded))
        batch = TextBatch.of(kept[Column.TEXT])
        scores = [
            pl.Series(signal.name.value, signal.score(batch), dtype=pl.Float64)
            for signal in self._signals
        ]
        scored = (
            kept.select(*CANDIDATE_COLUMNS)
            .with_columns(scores)
            .with_columns(self._tiers.expression())
        )
        candidates = scored.filter(pl.col(MiningColumn.TIER) != Tier.NONE.value)
        stats = ChunkStats(
            index=index,
            seen=chunk.height,
            scored=kept.height,
            minor_excluded=int(excluded.sum()),
            eligible=_eligible(identified),
        )
        return MinedChunk(candidates, stats)


def _eligible(identified: pl.DataFrame) -> tuple[StratumLanguageCount, ...]:
    counts = (
        identified.group_by(Column.STRATUM, Column.LANGUAGE)
        .len()
        .sort(Column.STRATUM, Column.LANGUAGE)
    )
    return tuple(
        StratumLanguageCount(stratum=stratum, language=language, eligible=eligible)
        for stratum, language, eligible in counts.iter_rows()
    )
