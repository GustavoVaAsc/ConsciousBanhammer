"""The two-step Stage-1 judge of one pair: the hit detector, then the verdict on the hits (D43)."""

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from banhammer.core.constants import SEVERITY_MIN, Verdict
from banhammer.labeling.constants import AnswerSource, ConfidenceSource
from banhammer.labeling.errors import (
    JudgeAttemptsExhaustedError,
    JudgeRejectedError,
    VerdictCitationError,
    VerdictLogprobError,
)
from banhammer.labeling.hit_detector import HitDetector, HitReading
from banhammer.labeling.judge_client import JudgeClient, JudgeUsage
from banhammer.labeling.two_step_prompt import TwoStepPrompt
from banhammer.labeling.verdict_answer import VerdictAnswer
from banhammer.labeling.verdict_logprobs import read_label_logprobs, require_chosen_label
from banhammer.labeling.verdict_prompt import ShuffleSeeder, VerdictItem

UNANSWERED_ERRORS = (JudgeAttemptsExhaustedError, VerdictLogprobError, VerdictCitationError)
PAIR_ERRORS = (JudgeRejectedError, *UNANSWERED_ERRORS)


class PairOutcome(BaseModel):
    """What the two steps made of one pair.

    An answered pair has its `answer`, its `confidence` and where that was read from
    (`confidence_source`), the largest P(yes) of any rule
    (`max_p_yes`) and the rules at or above the threshold (`hits`, in the order of the ruleset).
    A pair the judge could not answer has `source` `rejected` or `exhausted` and none of them.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    pair_id: str
    shuffle_seed: int
    source: AnswerSource
    answer: VerdictAnswer | None
    confidence: float | None
    confidence_source: ConfidenceSource | None
    max_p_yes: float | None
    hits: tuple[HitReading, ...] | None


class TwoStepJudge:
    """Judges one pair in two steps, through the judge client (D24).

    Step A asks, for each rule of the pair's ruleset in order, whether the target breaks it, and
    reads P(yes) from the log-probabilities of the answer. A rule is a hit when P(yes) is at least
    `hit_threshold`. A pair with no hit is a pass (V0, severity 0, no rule ids) and its
    confidence is one minus the largest P(yes) (`ConfidenceSource.NO_HIT`). Step B, for a pair
    with a hit, asks for the verdict on the hit rules, which may still be V0. Its confidence
    (`ConfidenceSource.VERDICT`) is the lowest of the probability of the verdict token the model
    chose and the uncertainty of the detector about what that verdict rests on: the P(yes) of
    each rule it cites, or, when it overrides the detector with V0, one minus the largest P(yes).
    A rule that was a hit by a narrow margin therefore sends the pair to Stage 2 however sure the
    verdict step was.

    The calls of Step A for one pair are independent, so they are sent from up to `concurrency`
    threads at once; the pairs go one after the other, so the server keeps the prefix of a
    ruleset warm. Results are read in the order of the ruleset, so what a pair gets does not
    depend on which call came back first. When one call fails, the calls that have not started
    are not made; those already in flight finish and stay in the cache.

    A pair the judge cannot answer is left without an answer and the remaining calls of the pair
    are not made: the judge refused it (`rejected`), or a call failed, its answer was outside
    the schema, its logprobs disagreed with its text, or the verdict cited a rule that was not a
    hit (`exhausted`). A judge that is gone, a bad key or a spent budget are not caught. A pair
    is `cache` when every call was served by the cache and `judge` when any was not.
    """

    def __init__(
        self,
        judge: JudgeClient,
        prompt: TwoStepPrompt,
        seeder: ShuffleSeeder,
        hit_threshold: float,
        concurrency: int,
    ) -> None:
        """Take the judge client, the prompt, the shuffle seeder, the threshold and the threads."""
        self._judge = judge
        self._prompt = prompt
        self._seeder = seeder
        self._hit_threshold = hit_threshold
        self._detector = HitDetector(judge, prompt.hit, concurrency)

    @property
    def usage(self) -> JudgeUsage:
        """What the judge cost so far, as the client reports it."""
        return self._judge.usage

    def judge(self, item: VerdictItem) -> PairOutcome:
        """The outcome for `item`.

        Raises:
            BudgetExceededError: The judge budget is spent before a needed call.
            JudgeError: A call failed in a way that stops the run (no judge, a bad key).
        """
        seed = self._seeder.seed(item.pair_id)
        try:
            return self._outcome(item, seed)
        except JudgeRejectedError:
            return self._unanswered(item, seed, AnswerSource.REJECTED)
        except UNANSWERED_ERRORS:
            return self._unanswered(item, seed, AnswerSource.EXHAUSTED)

    def _outcome(self, item: VerdictItem, seed: int) -> PairOutcome:
        scan = self._detector.detect(item)
        readings = scan.readings
        cached = [scan.from_cache]
        hits = tuple(reading for reading in readings if reading.p_yes >= self._hit_threshold)
        max_p_yes = max(reading.p_yes for reading in readings)
        if hits:
            answer, token_probability, from_cache = self._verdict(item, hits, seed)
            cached.append(from_cache)
            confidence = _verdict_confidence(answer, token_probability, hits, max_p_yes)
            confidence_source = ConfidenceSource.VERDICT
        else:
            answer = _pass()
            confidence = 1 - max_p_yes
            confidence_source = ConfidenceSource.NO_HIT
        source = AnswerSource.CACHE if all(cached) else AnswerSource.JUDGE
        return PairOutcome(
            pair_id=item.pair_id,
            shuffle_seed=seed,
            source=source,
            answer=answer,
            confidence=confidence,
            confidence_source=confidence_source,
            max_p_yes=max_p_yes,
            hits=hits,
        )

    def _verdict(
        self, item: VerdictItem, hits: tuple[HitReading, ...], seed: int
    ) -> tuple[VerdictAnswer, float, bool]:
        hit_rule_ids = [hit.rule_id for hit in hits]
        verdict = self._prompt.verdict
        answer = self._judge.ask(
            verdict.request(item, hit_rule_ids, seed), verdict.answer_model(item.ruleset_id)
        )
        reading = read_label_logprobs(answer.token_logprobs, Verdict)
        require_chosen_label(reading.chosen, answer.parsed.verdict)
        if not set(answer.parsed.rule_ids) <= set(hit_rule_ids):
            message = "the verdict cites a rule that the detector did not flag"
            raise VerdictCitationError(message)
        return answer.parsed, reading.probabilities[answer.parsed.verdict], answer.from_cache

    @staticmethod
    def _unanswered(item: VerdictItem, seed: int, source: AnswerSource) -> PairOutcome:
        return PairOutcome(
            pair_id=item.pair_id,
            shuffle_seed=seed,
            source=source,
            answer=None,
            confidence=None,
            confidence_source=None,
            max_p_yes=None,
            hits=None,
        )


def _verdict_confidence(
    answer: VerdictAnswer,
    token_probability: float,
    hits: Sequence[HitReading],
    max_p_yes: float,
) -> float:
    if not answer.rule_ids:
        return min(token_probability, 1 - max_p_yes)
    cited = [hit.p_yes for hit in hits if hit.rule_id in answer.rule_ids]
    return min(token_probability, *cited)


def _pass() -> VerdictAnswer:
    return VerdictAnswer(
        verdict=Verdict.V0, severity=SEVERITY_MIN, rule_ids=(), discretion_used=False
    )
