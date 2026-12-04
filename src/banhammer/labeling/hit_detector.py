"""Step A of the Stage-1 judge: the P(yes) of every rule of a pair's ruleset (D43)."""

import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from banhammer.labeling.constants import HitLabel
from banhammer.labeling.errors import (
    JudgeAttemptsExhaustedError,
    JudgeRejectedError,
    VerdictLogprobError,
)
from banhammer.labeling.hit_prompt import HitPrompt
from banhammer.labeling.judge_client import JudgeClient, JudgeUsage
from banhammer.labeling.verdict_logprobs import read_label_logprobs, require_chosen_label
from banhammer.labeling.verdict_prompt import VerdictItem

HIT_CALL_ERRORS = (JudgeRejectedError, JudgeAttemptsExhaustedError, VerdictLogprobError)


class HitReading(BaseModel):
    """The detector's P(yes) for one rule of a pair."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule_id: str
    p_yes: float = Field(ge=0, le=1)


@dataclass(frozen=True)
class HitScan:
    """The readings of one pair, one per rule in the order of its ruleset.

    `from_cache` is true when every call of the scan was served by the call cache.
    """

    readings: tuple[HitReading, ...]
    from_cache: bool


class HitDetector:
    """Asks, for each rule of a pair's ruleset, whether the target breaks it, and reads P(yes).

    The calls for one pair are independent, so they are sent from up to `concurrency` threads at
    once; P(yes) is read from the log-probabilities of the verdict token of each answer, whatever
    the variant of the prompt, and the readings are given in the order of the ruleset, so what a
    pair gets does not depend on which call came back first. When one call fails, the calls that
    have not started are not made; those already in flight finish and stay in the cache. The
    failure that decides the pair is one that stops the run (a budget stop, a lost judge, a bad
    key) before a refusal or an unusable answer, which only leave their pair unscanned.
    """

    def __init__(self, judge: JudgeClient, prompt: HitPrompt, concurrency: int) -> None:
        """Take the judge client, the prompt of step A and the number of threads."""
        self._judge = judge
        self._prompt = prompt
        self._concurrency = concurrency

    @property
    def usage(self) -> JudgeUsage:
        """What the judge cost so far, as the client reports it."""
        return self._judge.usage

    def detect(self, item: VerdictItem) -> HitScan:
        """The P(yes) of every rule of the ruleset of `item`.

        Raises:
            JudgeRejectedError: The judge refused a call of the pair.
            JudgeAttemptsExhaustedError: A call failed on every attempt.
            VerdictLogprobError: The logprobs of an answer disagree with its text.
            BudgetExceededError: The judge budget is spent before a needed call.
            JudgeError: A call failed in a way that stops the run (no judge, a bad key).
        """
        rule_ids = self._prompt.rule_ids(item.ruleset_id)
        stop = threading.Event()
        with ThreadPoolExecutor(max_workers=self._concurrency) as pool:
            futures = [
                pool.submit(self._p_yes_unless_stopped, item, stop, rule_id) for rule_id in rule_ids
            ]
            raised = [future.exception() for future in futures]
        failures = [failure for failure in raised if failure is not None]
        if failures:
            raise _most_serious(failures)
        asked = [result for future in futures if (result := future.result()) is not None]
        return HitScan(
            readings=tuple(
                HitReading(rule_id=rule_id, p_yes=p_yes)
                for rule_id, (p_yes, _) in zip(rule_ids, asked, strict=True)
            ),
            from_cache=all(from_cache for _, from_cache in asked),
        )

    def _p_yes_unless_stopped(
        self, item: VerdictItem, stop: threading.Event, rule_id: str
    ) -> tuple[float, bool] | None:
        if stop.is_set():
            return None
        try:
            return self._p_yes(item, rule_id)
        except Exception:
            stop.set()
            raise

    def _p_yes(self, item: VerdictItem, rule_id: str) -> tuple[float, bool]:
        answer = self._judge.ask(self._prompt.request(item, rule_id), self._prompt.answer_model)
        reading = read_label_logprobs(answer.token_logprobs, HitLabel)
        require_chosen_label(reading.chosen, answer.parsed.verdict)
        return reading.probabilities[HitLabel.YES], answer.from_cache


def _most_serious(failures: Sequence[BaseException]) -> BaseException:
    """The failure that decides the pair: one that stops the run, else the first in rule order.

    A refusal or an unusable answer only leaves its pair unscanned, so it must not hide a
    budget stop, a lost judge or a bad key that another call of the same pair met.
    """
    return next(
        (failure for failure in failures if not isinstance(failure, HIT_CALL_ERRORS)), failures[0]
    )
