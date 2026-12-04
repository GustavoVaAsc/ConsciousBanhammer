"""Scores the hit detector's P(yes) against the owner's labels at a list of thresholds."""

from collections.abc import Sequence
from dataclasses import dataclass

from banhammer.labeling.dev_records import DevSource
from banhammer.labeling.hit_bakeoff_records import FalsePositiveHit, ScoreTable, ThresholdScore
from banhammer.labeling.hit_detector import HitReading


@dataclass(frozen=True)
class ScannedPair:
    """One pair the detector scanned: its dev half, whether the owner found a violation, readings.

    `violation` is true when the owner's verdict is not V0.
    """

    pair_id: str
    half: DevSource
    violation: bool
    readings: tuple[HitReading, ...]

    @property
    def max_p_yes(self) -> float:
        """The largest P(yes) of any rule of the pair."""
        return max(reading.p_yes for reading in self.readings)


@dataclass(frozen=True)
class BakeoffScores:
    """The scores of a bake-off run: overall, per dev half, and the false-positive rule hits."""

    overall: ScoreTable
    by_half: dict[DevSource, ScoreTable]
    false_positive_hits: tuple[FalsePositiveHit, ...]


class BakeoffScorer:
    """Scores "the largest P(yes) of a pair is at least t" against the owner's violations.

    A pair is flagged at `t` when its largest P(yes) is at least `t`. The scores are counted for
    all pairs and for each dev half, a half with no pair having zero counts. The false-positive
    hits are the rule readings of the pairs the owner found clean whose P(yes) is at least the
    lowest threshold, highest first and then in pair and rule order, which is every rule that
    made such a pair a false positive at any threshold.
    """

    def __init__(self, thresholds: Sequence[float]) -> None:
        """Take the thresholds, strictly increasing, from `hit_bakeoff.thresholds`."""
        self._thresholds = tuple(thresholds)

    @property
    def thresholds(self) -> tuple[float, ...]:
        """The thresholds the scores are given at."""
        return self._thresholds

    def score(self, scanned: Sequence[ScannedPair]) -> BakeoffScores:
        """The scores of `scanned`, one entry per pair."""
        return BakeoffScores(
            overall=self._table(scanned),
            by_half={
                half: self._table([pair for pair in scanned if pair.half is half])
                for half in DevSource
            },
            false_positive_hits=self._false_positive_hits(scanned),
        )

    def _table(self, scanned: Sequence[ScannedPair]) -> ScoreTable:
        return ScoreTable(
            pairs=len(scanned),
            violations=sum(pair.violation for pair in scanned),
            thresholds=tuple(self._threshold_score(scanned, t) for t in self._thresholds),
        )

    @staticmethod
    def _threshold_score(scanned: Sequence[ScannedPair], threshold: float) -> ThresholdScore:
        flagged = [pair for pair in scanned if pair.max_p_yes >= threshold]
        true_positives = sum(pair.violation for pair in flagged)
        false_positives = len(flagged) - true_positives
        false_negatives = sum(pair.violation for pair in scanned) - true_positives
        return ThresholdScore(
            threshold=threshold,
            true_positives=true_positives,
            false_positives=false_positives,
            false_negatives=false_negatives,
            precision=_ratio(true_positives, true_positives + false_positives),
            recall=_ratio(true_positives, true_positives + false_negatives),
        )

    def _false_positive_hits(self, scanned: Sequence[ScannedPair]) -> tuple[FalsePositiveHit, ...]:
        lowest = self._thresholds[0]
        hits = [
            FalsePositiveHit(pair_id=pair.pair_id, rule_id=reading.rule_id, p_yes=reading.p_yes)
            for pair in scanned
            if not pair.violation
            for reading in pair.readings
            if reading.p_yes >= lowest
        ]
        return tuple(sorted(hits, key=lambda hit: (-hit.p_yes, hit.pair_id, hit.rule_id)))


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None
