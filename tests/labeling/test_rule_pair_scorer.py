from pathlib import Path

import pytest

from banhammer.labeling import (
    RULE_PAIR_PROMPT_VERSION,
    Budget,
    CallCache,
    Combination,
    JudgeClient,
    PairJudgement,
    RulePairLabel,
    RulePairPrompt,
    RulePairScorer,
    VerdictLogprobError,
)
from judge_double import (
    MODEL,
    REVISION,
    FakeJudgeBackend,
    labeling_settings,
    rule_pair_backend,
    verdict_tokens,
)

FIRST = "No <act> toward <group>."
SECOND = "No <act> toward anyone."


def scorer_for(tmp_path: Path, backend: FakeJudgeBackend) -> RulePairScorer:
    cache = CallCache(tmp_path / "calls.jsonl")
    budget = Budget(100, cache.cost_of(MODEL, REVISION, RULE_PAIR_PROMPT_VERSION))
    judge = JudgeClient(backend, cache, budget, labeling_settings())
    return RulePairScorer(judge, RulePairPrompt(MODEL, REVISION))


def position_biased(first: str, second: str) -> float:
    return 0.9 if first == FIRST else 0.2


def test_a_pair_is_asked_in_both_orders_and_each_has_its_own_p_same(tmp_path: Path) -> None:
    backend = rule_pair_backend(position_biased)
    judgement = scorer_for(tmp_path, backend).score(FIRST, SECOND)
    assert judgement.forward.p_same == pytest.approx(0.9)
    assert judgement.backward.p_same == pytest.approx(0.2)
    assert judgement.forward.verdict is RulePairLabel.SAME
    assert judgement.backward.verdict is RulePairLabel.DIFFERENT
    assert len(backend.requests) == 2


def test_the_two_combinations_take_the_lower_or_the_mean(tmp_path: Path) -> None:
    judgement = scorer_for(tmp_path, rule_pair_backend(position_biased)).score(FIRST, SECOND)
    assert judgement.p_same(Combination.MIN) == pytest.approx(0.2)
    assert judgement.p_same(Combination.MEAN) == pytest.approx(0.55)


def test_a_repeated_pair_is_served_from_the_cache_with_the_same_score(tmp_path: Path) -> None:
    backend = rule_pair_backend(position_biased)
    scorer = scorer_for(tmp_path, backend)
    first = scorer.score(FIRST, SECOND)
    again = scorer.score(FIRST, SECOND)
    assert again == first
    assert len(backend.requests) == 2
    assert scorer.usage.calls_this_run == 2


def test_an_answer_without_logprobs_is_not_turned_into_a_score(tmp_path: Path) -> None:
    backend = FakeJudgeBackend(lambda _r: '{"verdict":"same"}')
    with pytest.raises(VerdictLogprobError):
        scorer_for(tmp_path, backend).score(FIRST, SECOND)


def test_a_judgement_is_a_frozen_record() -> None:
    assert PairJudgement.model_config["frozen"] is True


def test_a_label_that_the_generated_token_does_not_start_is_an_error(tmp_path: Path) -> None:
    backend = FakeJudgeBackend(
        lambda _r: '{"verdict":"different"}',
        tokens=lambda _r: verdict_tokens({RulePairLabel.SAME: 0.9, RulePairLabel.DIFFERENT: 0.1}),
    )
    with pytest.raises(VerdictLogprobError, match="generated token"):
        scorer_for(tmp_path, backend).score(FIRST, SECOND)
