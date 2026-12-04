"""The two steps of one pair for the Step-B comparison: cached hits, then a hosted verdict (D43)."""

from collections.abc import Sequence

from banhammer.labeling.hit_detector import HitDetector, HitReading
from banhammer.labeling.judge_client import JudgeUsage
from banhammer.labeling.verdict_prompt import ShuffleSeeder, VerdictItem
from banhammer.labeling.verdict_step import VerdictResult, VerdictStep


class StepBJudge:
    """Reads the rules a pair hits from the detector and asks the hosted step for the verdict.

    The detector and the verdict step come with their own judge clients, so Step A can be served
    from a call cache that no judge can write to while Step B goes to a hosted model. A rule is a
    hit when its P(yes) is at least `hit_threshold`. The hit rules are shuffled for the verdict
    prompt from a seed of the pair id, as in Stage 1 (D17).
    """

    def __init__(
        self,
        detector: HitDetector,
        step: VerdictStep,
        seeder: ShuffleSeeder,
        hit_threshold: float,
    ) -> None:
        """Take the detector, the verdict step, the shuffle seeder and the hit threshold."""
        self._detector = detector
        self._step = step
        self._seeder = seeder
        self._hit_threshold = hit_threshold

    @property
    def usage(self) -> JudgeUsage:
        """What the hosted judge of Step B cost so far, as its client reports it."""
        return self._step.usage

    def hits(self, item: VerdictItem) -> tuple[HitReading, ...]:
        """The rules of `item` at or above the hit threshold, in the order of the ruleset.

        Raises:
            JudgeRejectedError, JudgeAttemptsExhaustedError, VerdictLogprobError: A cached answer
                of Step A cannot be read (`HitDetector.detect`).
            CacheMissError: A call of Step A is not in the call cache.
        """
        readings = self._detector.detect(item).readings
        return tuple(reading for reading in readings if reading.p_yes >= self._hit_threshold)

    def verdict(self, item: VerdictItem, hits: Sequence[HitReading]) -> VerdictResult:
        """The hosted verdict of `item` on its `hits`.

        Raises:
            VerdictLogprobError, VerdictCitationError, JudgeRejectedError,
            JudgeAttemptsExhaustedError: The pair is left unanswered (`VerdictStep.ask`).
            BudgetExceededError: The dollar cap is reached before the call.
            JudgeError: A call failed in a way that stops the run (no key, no credit).
        """
        return self._step.ask(item, hits, self._seeder.seed(item.pair_id))
