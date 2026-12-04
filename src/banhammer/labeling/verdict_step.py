"""Step B of the Stage-1 judge: the verdict on the rules the hit detector flagged (D43)."""

from collections.abc import Sequence
from dataclasses import dataclass

from banhammer.core.constants import Verdict
from banhammer.labeling.errors import VerdictCitationError
from banhammer.labeling.hit_detector import HitReading
from banhammer.labeling.judge_client import JudgeClient, JudgeUsage
from banhammer.labeling.verdict_answer import VerdictAnswer
from banhammer.labeling.verdict_logprobs import read_label_logprobs, require_chosen_label
from banhammer.labeling.verdict_prompt import VerdictItem, VerdictPrompt


@dataclass(frozen=True)
class VerdictResult:
    """The checked answer of Step B, the probability of its verdict token and where it came from.

    `prompt_tokens` and `cached_prompt_tokens` come with the answer (`JudgeAnswer`); the second
    is None when the provider gave no figure.
    """

    answer: VerdictAnswer
    token_probability: float
    from_cache: bool
    prompt_tokens: int = 0
    cached_prompt_tokens: int | None = None


class VerdictStep:
    """Asks the judge for the verdict of a pair on its hit rules, and checks what comes back.

    The answer must come with logprobs that agree with its text, so that the probability of the
    verdict token can be read, and may cite only rules that the detector flagged. The judge
    client and the prompt it is given decide which judge answers.
    """

    def __init__(self, judge: JudgeClient, prompt: VerdictPrompt) -> None:
        """Take the judge client and the prompt of step B."""
        self._judge = judge
        self._prompt = prompt

    @property
    def usage(self) -> JudgeUsage:
        """What the judge cost so far, as the client reports it."""
        return self._judge.usage

    def ask(self, item: VerdictItem, hits: Sequence[HitReading], seed: int) -> VerdictResult:
        """The verdict of `item` on `hits`, with the rules shuffled from `seed`.

        Raises:
            VerdictLogprobError: The logprobs of the answer disagree with its text.
            VerdictCitationError: The verdict cites a rule that the detector did not flag.
            BudgetExceededError: The judge budget is spent before a needed call.
            JudgeRejectedError: The judge refused the input.
            JudgeAttemptsExhaustedError: Every attempt failed.
            JudgeError: A call failed in a way that stops the run (no judge, a bad key).
        """
        hit_rule_ids = [hit.rule_id for hit in hits]
        answer = self._judge.ask(
            self._prompt.request(item, hit_rule_ids, seed),
            self._prompt.answer_model(item.ruleset_id),
        )
        reading = read_label_logprobs(answer.token_logprobs, Verdict)
        require_chosen_label(reading.chosen, answer.parsed.verdict)
        if not set(answer.parsed.rule_ids) <= set(hit_rule_ids):
            message = "the verdict cites a rule that the detector did not flag"
            raise VerdictCitationError(message)
        return VerdictResult(
            answer=answer.parsed,
            token_probability=reading.probabilities[answer.parsed.verdict],
            from_cache=answer.from_cache,
            prompt_tokens=answer.prompt_tokens,
            cached_prompt_tokens=answer.cached_prompt_tokens,
        )
