"""The judge's P(same) for a pair of rules, asked in both orders."""

from pydantic import BaseModel, ConfigDict, Field

from banhammer.labeling.constants import Combination, RulePairLabel
from banhammer.labeling.errors import VerdictLogprobError
from banhammer.labeling.judge_client import JudgeClient, JudgeUsage
from banhammer.labeling.rule_pair_prompt import RulePairPrompt, RulePairVerdict
from banhammer.labeling.verdict_logprobs import read_label_logprobs


class OrderJudgement(BaseModel):
    """The judge's answer for one order: the label it gave and the probability of `same`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    verdict: RulePairLabel
    p_same: float = Field(ge=0, le=1)


class PairJudgement(BaseModel):
    """The answers for a pair in both orders.

    `forward` shows the first rule first and `backward` the second first, so a `narrower` in one
    is a `broader` in the other when the judge is consistent.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    forward: OrderJudgement
    backward: OrderJudgement

    def p_same(self, combination: Combination) -> float:
        """One score for the pair: the lower of the two orders, or their mean."""
        probabilities = (self.forward.p_same, self.backward.p_same)
        if combination is Combination.MIN:
            return min(probabilities)
        return sum(probabilities) / len(probabilities)


class RulePairScorer:
    """Asks the judge about a pair of rules in both orders, through the judge client.

    P(same) is read from the log-probabilities of the first token of the label, normalised among
    the labels, so it is a continuous score and not the 0 or 1 of a verbalised answer. A pair is
    asked in both orders because a small model leans on position; how the two are combined is
    the caller's choice (`PairJudgement.p_same`).
    """

    def __init__(self, judge: JudgeClient, prompt: RulePairPrompt) -> None:
        """Take the judge client and the prompt; the client owns the cache and the budget."""
        self._judge = judge
        self._prompt = prompt

    @property
    def usage(self) -> JudgeUsage:
        """What the judge cost so far, as the client reports it."""
        return self._judge.usage

    def score(self, text_a: str, text_b: str) -> PairJudgement:
        """The judgement of the pair, `text_a` first and then `text_b` first.

        Raises:
            VerdictLogprobError: An answer has no usable logprobs, or its label and its tokens
                disagree.
            JudgeError: A call failed; the answers received so far stay in the call cache.
            BudgetExceededError: The judge budget is spent before a needed call.
        """
        return PairJudgement(forward=self._ask(text_a, text_b), backward=self._ask(text_b, text_a))

    def _ask(self, first: str, second: str) -> OrderJudgement:
        answer = self._judge.ask(self._prompt.request(first, second), RulePairVerdict)
        reading = read_label_logprobs(answer.token_logprobs, RulePairLabel)
        if reading.chosen is not answer.parsed.verdict:
            message = "the label of the answer is not the one its generated token starts"
            raise VerdictLogprobError(message)
        return OrderJudgement(
            verdict=answer.parsed.verdict, p_same=reading.probabilities[RulePairLabel.SAME]
        )
