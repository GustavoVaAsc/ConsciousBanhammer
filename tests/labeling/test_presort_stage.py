import json
import logging
from collections.abc import Callable
from pathlib import Path

import pytest

from banhammer.core.constants import Language
from banhammer.labeling import (
    PRESORT_METRICS_FILE_NAME,
    PRESORT_QUEUE_FILE_NAME,
    RULE_PAIR_PROMPT_VERSION,
    Budget,
    BudgetExceededError,
    CallCache,
    Combination,
    GeneratedToken,
    JudgeAttemptsExhaustedError,
    JudgeCallSettings,
    JudgeClient,
    JudgeRejectedError,
    JudgeRequest,
    JudgeTransientError,
    PresortMetrics,
    PresortProvenance,
    PresortSettings,
    PresortSource,
    PresortStage,
    PresortStore,
    PresortValidator,
    RulePairLabel,
    RulePairPrompt,
    RulePairScorer,
    UnscoredShareError,
)
from banhammer.rules import (
    ENTAILMENT_DECISIONS_FILE_NAME,
    PairOutcome,
    ReviewDecisionError,
    ReviewFiles,
    ReviewQueueBuilder,
    RuleCorpus,
    RulesStore,
    ScoredPair,
)
from judge_double import (
    MODEL,
    REVISION,
    FakeJudgeBackend,
    judge_model,
    labeling_settings,
    rule_pair_backend,
    rules_asked,
    verdict_tokens,
)
from rule_corpus_builders import make_ruleset

CORPUS = RuleCorpus(
    rulesets=(
        make_ruleset("a", [("a-1", "No insults."), ("a-2", "No spam.")]),
        make_ruleset(
            "b", [("b-1", "No insultos."), ("b-2", "Nada de spam.")], language=Language.ES
        ),
        make_ruleset("c", [("c-1", "Be kind.")]),
    )
)
TEXTS = dict(zip(CORPUS.rule_ids, CORPUS.item_texts, strict=True))
QUEUED = [("a-1", "b-1"), ("a-1", "c-1"), ("a-2", "c-1")]
DECIDED = [("a-2", "b-2", True), ("b-1", "c-1", False)]


def pair(rule_a: str, rule_b: str, cosine: float) -> ScoredPair:
    return ScoredPair(
        rule_a=rule_a,
        rule_b=rule_b,
        cosine=cosine,
        p_entail_ab=0.9,
        p_entail_ba=0.6,
        outcome=PairOutcome.REVIEW,
    )


def p_same_by_pair(first: str, second: str) -> float:
    scores = {
        frozenset({TEXTS["a-1"], TEXTS["b-1"]}): 0.9,
        frozenset({TEXTS["a-1"], TEXTS["c-1"]}): 0.02,
        frozenset({TEXTS["a-2"], TEXTS["c-1"]}): 0.4,
        frozenset({TEXTS["a-2"], TEXTS["b-2"]}): 0.8,
    }
    return scores.get(frozenset({first, second}), 0.01)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    store = RulesStore(tmp_path / "out")
    store.write_corpus(CORPUS)
    queued = [pair("a-1", "b-1", 0.8), pair("a-1", "c-1", 0.7), pair("a-2", "c-1", 0.65)]
    store.write_candidate_pairs([*queued, pair("a-2", "b-2", 0.9)])
    review = ReviewFiles(tmp_path / "review")
    review.write_entailment_queue(ReviewQueueBuilder(CORPUS).entailment_items(queued))
    decisions = [
        json.dumps({"rule_a": a, "rule_b": b, "accept": accept}) for a, b, accept in DECIDED
    ]
    (tmp_path / "review" / ENTAILMENT_DECISIONS_FILE_NAME).write_text(
        "\n".join(decisions) + "\n", encoding="utf-8"
    )
    return tmp_path


def stage_for(
    workspace: Path,
    backend: FakeJudgeBackend,
    combination: Combination = Combination.MIN,
    max_calls: int = 100,
    max_unscored_share: float = 0.0,
) -> tuple[PresortStage, CallCache]:
    settings = labeling_settings(workspace / "labeling")
    cache = CallCache(workspace / "calls.jsonl")
    budget = Budget(max_calls, cache.cost_of(MODEL, REVISION, RULE_PAIR_PROMPT_VERSION))
    judge = JudgeClient(backend, cache, budget, settings)
    presort = PresortSettings(
        max_calls=max_calls,
        max_unscored_share=max_unscored_share,
        combination=combination,
        thresholds=(0.05, 0.5),
    )
    provenance = PresortProvenance(
        judge=judge_model(),
        labeling=JudgeCallSettings.model_validate(settings.model_dump()),
        presort=presort,
    )
    stage = PresortStage(
        RulePairScorer(judge, RulePairPrompt(MODEL, REVISION)),
        PresortSource(RulesStore(workspace / "out"), ReviewFiles(workspace / "review")),
        PresortStore(workspace / "review", workspace / "out"),
        PresortValidator(combination, presort.thresholds),
        provenance,
    )
    return stage, cache


def sorted_queue(workspace: Path) -> list[dict[str, object]]:
    text = (workspace / "review" / PRESORT_QUEUE_FILE_NAME).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def run(
    workspace: Path,
    respond: Callable[[str, str], float] = p_same_by_pair,
    combination: Combination = Combination.MIN,
) -> tuple[PresortMetrics, FakeJudgeBackend]:
    backend = rule_pair_backend(respond)
    stage, cache = stage_for(workspace, backend, combination)
    try:
        return stage.run(), backend
    finally:
        cache.close()


def test_the_queue_is_sorted_by_p_same_and_keeps_every_pair(workspace: Path) -> None:
    run(workspace)
    lines = sorted_queue(workspace)
    assert [(line["rule_a"], line["rule_b"]) for line in lines] == [
        ("a-1", "b-1"),
        ("a-2", "c-1"),
        ("a-1", "c-1"),
    ]
    assert {(line["rule_a"], line["rule_b"]) for line in lines} == set(QUEUED)
    scores = [line["p_same"] for line in lines]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] == pytest.approx(0.9)


def test_each_line_carries_the_review_fields_and_the_judge_answers_of_both_orders(
    workspace: Path,
) -> None:
    run(workspace)
    first = sorted_queue(workspace)[0]
    assert first["text_a"] == TEXTS["a-1"]
    assert first["cosine"] == 0.8
    assert (first["p_same_ab"], first["p_same_ba"]) == (pytest.approx(0.9), pytest.approx(0.9))
    assert (first["verdict_ab"], first["verdict_ba"]) == ("same", "same")


def test_the_stage_ranks_and_annotates_only(workspace: Path) -> None:
    decisions = workspace / "review" / ENTAILMENT_DECISIONS_FILE_NAME
    before = decisions.read_bytes()
    run(workspace)
    assert decisions.read_bytes() == before
    assert sorted(path.name for path in (workspace / "review").iterdir()) == [
        ENTAILMENT_DECISIONS_FILE_NAME,
        "entailment_review_queue.jsonl",
        PRESORT_QUEUE_FILE_NAME,
    ]


def test_the_combination_of_the_two_orders_decides_the_order_of_the_queue(
    workspace: Path,
) -> None:
    def biased(first: str, second: str) -> float:
        if {first, second} == {TEXTS["a-2"], TEXTS["c-1"]}:
            return 0.95 if first == TEXTS["a-2"] else 0.0
        return 0.4 if {first, second} == {TEXTS["a-1"], TEXTS["b-1"]} else 0.01

    run(workspace, biased, combination=Combination.MIN)
    by_min = [(line["rule_a"], line["rule_b"]) for line in sorted_queue(workspace)]
    run(workspace, biased, combination=Combination.MEAN)
    by_mean = [(line["rule_a"], line["rule_b"]) for line in sorted_queue(workspace)]
    assert by_min[0] == ("a-1", "b-1")
    assert by_mean[0] == ("a-2", "c-1")


def test_the_metrics_hold_the_counts_the_calls_and_the_validation(workspace: Path) -> None:
    metrics, backend = run(workspace)
    written = PresortMetrics.model_validate_json(
        (workspace / "out" / PRESORT_METRICS_FILE_NAME).read_text(encoding="utf-8")
    )
    assert written == metrics
    assert (metrics.queue_pairs, metrics.decided_pairs) == (3, 2)
    assert len(backend.requests) == (3 + 2) * 2
    assert (metrics.calls_this_run, metrics.cache_calls_total) == (10.0, 10.0)
    assert metrics.prompt_version == RULE_PAIR_PROMPT_VERSION
    assert (metrics.all_decided.pairs, metrics.all_decided.accepted) == (2, 1)
    assert metrics.all_decided.rankings["p_same_min"].roc_auc == 1.0
    assert metrics.in_candidates is not None
    assert metrics.in_candidates.pairs == 1
    assert set(metrics.in_candidates.rankings) >= {"cosine", "nli_min"}
    assert set(metrics.all_decided.rankings) == {"p_same_min", "p_same_mean"}
    low, high = metrics.all_decided.thresholds
    assert (low.accepted_lost, high.accepted_lost) == (0, 0)
    assert high.queue_removed_share == pytest.approx(2 / 3)


def test_a_rerun_is_served_from_the_cache(workspace: Path) -> None:
    run(workspace)
    first = sorted_queue(workspace)
    metrics, backend = run(workspace)
    assert backend.requests == []
    assert metrics.calls_this_run == 0
    assert metrics.cache_calls_total == 10.0
    assert sorted_queue(workspace) == first


def test_an_empty_queue_gives_an_empty_sorted_queue_and_the_validation(workspace: Path) -> None:
    ReviewFiles(workspace / "review").write_entailment_queue([])
    metrics, _ = run(workspace)
    assert sorted_queue(workspace) == []
    assert metrics.queue_pairs == 0
    assert metrics.all_decided.thresholds[0].queue_removed_share is None


def test_no_decisions_leave_nothing_to_validate_and_the_queue_still_sorts(
    workspace: Path,
) -> None:
    (workspace / "review" / ENTAILMENT_DECISIONS_FILE_NAME).unlink()
    metrics, _ = run(workspace)
    assert metrics.decided_pairs == 0
    assert metrics.in_candidates is None
    assert metrics.all_decided.rankings["p_same_min"].roc_auc is None
    assert len(sorted_queue(workspace)) == 3


def test_a_decision_for_a_rule_that_is_not_in_the_corpus_stops_before_any_call(
    workspace: Path,
) -> None:
    decisions = workspace / "review" / ENTAILMENT_DECISIONS_FILE_NAME
    decisions.write_text('{"rule_a": "a-1", "rule_b": "zzz-9", "accept": true}\n', encoding="utf-8")
    backend = rule_pair_backend(p_same_by_pair)
    stage, cache = stage_for(workspace, backend)
    with pytest.raises(ReviewDecisionError, match="zzz-9"):
        stage.run()
    cache.close()
    assert backend.requests == []
    assert not (workspace / "review" / PRESORT_QUEUE_FILE_NAME).exists()


def test_the_budget_stop_keeps_the_calls_and_writes_nothing(workspace: Path) -> None:
    backend = rule_pair_backend(p_same_by_pair)
    stage, cache = stage_for(workspace, backend, max_calls=3)
    with pytest.raises(BudgetExceededError):
        stage.run()
    assert len(cache) == 3
    cache.close()
    assert not (workspace / "review" / PRESORT_QUEUE_FILE_NAME).exists()
    assert not (workspace / "out" / PRESORT_METRICS_FILE_NAME).exists()
    metrics, backend = run(workspace)
    assert len(backend.requests) == 10 - 3
    assert metrics.cache_calls_total == 10.0


def refusing(*refused: tuple[str, str]) -> FakeJudgeBackend:
    banned = {frozenset((TEXTS[a], TEXTS[b])) for a, b in refused}

    def respond(request: JudgeRequest) -> str:
        first, second = rules_asked(request)
        if frozenset((first, second)) in banned:
            raise JudgeRejectedError("judge refused the input with status 400")
        same = p_same_by_pair(first, second) >= 0.5
        return json.dumps({"verdict": (RulePairLabel.SAME if same else RulePairLabel.DIFFERENT)})

    def tokens(request: JudgeRequest) -> tuple[GeneratedToken, ...]:
        same = p_same_by_pair(*rules_asked(request))
        return verdict_tokens({RulePairLabel.SAME: same, RulePairLabel.DIFFERENT: 1 - same})

    return FakeJudgeBackend(respond, tokens=tokens)


def test_a_refused_queued_pair_is_kept_with_null_scores_sorted_last_and_counted(
    workspace: Path,
) -> None:
    stage, cache = stage_for(workspace, refusing(("a-1", "c-1")), max_unscored_share=0.2)
    metrics = stage.run()
    cache.close()
    lines = sorted_queue(workspace)
    assert [(line["rule_a"], line["rule_b"]) for line in lines][-1] == ("a-1", "c-1")
    assert {(line["rule_a"], line["rule_b"]) for line in lines} == set(QUEUED)
    last = lines[-1]
    assert [last[name] for name in ("p_same", "p_same_ab", "p_same_ba")] == [None] * 3
    assert [last["verdict_ab"], last["verdict_ba"]] == [None, None]
    assert [line["p_same"] for line in lines[:2]] == [pytest.approx(0.9), pytest.approx(0.4)]
    assert (metrics.queue_unscored, metrics.decided_unscored) == (1, 0)
    assert metrics.all_decided.thresholds[1].queue_removed_share == pytest.approx(1 / 3)


def test_a_refused_decided_pair_is_left_out_of_the_validation_and_counted(
    workspace: Path,
) -> None:
    stage, cache = stage_for(workspace, refusing(("b-1", "c-1")), max_unscored_share=0.2)
    metrics = stage.run()
    cache.close()
    assert (metrics.decided_pairs, metrics.decided_unscored) == (2, 1)
    assert metrics.all_decided.pairs == 1
    assert metrics.queue_unscored == 0
    assert len(sorted_queue(workspace)) == 3


def test_unscored_pairs_up_to_the_share_pass_and_one_more_stops_the_stage(
    workspace: Path,
) -> None:
    at_the_limit, cache = stage_for(workspace, refusing(("a-1", "c-1")), max_unscored_share=0.2)
    at_the_limit.run()
    cache.close()
    (workspace / "review" / PRESORT_QUEUE_FILE_NAME).unlink()
    (workspace / "out" / PRESORT_METRICS_FILE_NAME).unlink()
    (workspace / "calls.jsonl").unlink()
    over, cache = stage_for(
        workspace, refusing(("a-1", "c-1"), ("a-2", "c-1")), max_unscored_share=0.2
    )
    with pytest.raises(UnscoredShareError, match="2 of 5 pairs") as error:
        over.run()
    cache.close()
    assert TEXTS["a-1"] not in str(error.value)
    assert not (workspace / "review" / PRESORT_QUEUE_FILE_NAME).exists()
    assert not (workspace / "out" / PRESORT_METRICS_FILE_NAME).exists()


def test_a_judge_that_refuses_everything_stops_at_the_first_pair_over_the_share(
    workspace: Path,
) -> None:
    def refuse(_request: object) -> str:
        raise JudgeRejectedError("judge refused the input with status 400")

    backend = FakeJudgeBackend(refuse)
    stage, cache = stage_for(workspace, backend, max_unscored_share=0.1)
    with pytest.raises(UnscoredShareError):
        stage.run()
    cache.close()
    assert len(backend.requests) == 1


def test_a_pair_whose_attempts_run_out_fails_the_run_naming_the_two_rule_ids(
    workspace: Path,
) -> None:
    def broken(_request: object) -> str:
        raise JudgeTransientError("503")

    stage, cache = stage_for(workspace, FakeJudgeBackend(broken), max_unscored_share=1.0)
    with pytest.raises(JudgeAttemptsExhaustedError, match="a-1 and b-1") as error:
        stage.run()
    cache.close()
    assert not [text for text in TEXTS.values() if text in str(error.value)]
    assert not (workspace / "review" / PRESORT_QUEUE_FILE_NAME).exists()
    assert not (workspace / "out" / PRESORT_METRICS_FILE_NAME).exists()


def test_an_answer_without_usable_logprobs_leaves_the_pair_unscored(workspace: Path) -> None:
    stage, cache = stage_for(
        workspace,
        FakeJudgeBackend(lambda _r: '{"verdict":"same"}'),
        max_unscored_share=1.0,
    )
    metrics = stage.run()
    cache.close()
    assert (metrics.queue_unscored, metrics.decided_unscored) == (3, 2)
    assert all(line["p_same"] is None for line in sorted_queue(workspace))


def test_too_many_answers_without_usable_logprobs_fail_the_run_without_writing(
    workspace: Path, caplog: pytest.LogCaptureFixture
) -> None:
    stage, cache = stage_for(workspace, FakeJudgeBackend(lambda _r: '{"verdict":"same"}'))
    with pytest.raises(UnscoredShareError):
        stage.run()
    cache.close()
    assert not [text for text in TEXTS.values() if text in caplog.text]
    assert not (workspace / "review" / PRESORT_QUEUE_FILE_NAME).exists()


def test_the_logs_hold_counts_and_no_rule_text(
    workspace: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    run(workspace)
    assert "3 queued pairs" in caplog.text
    assert not [text for text in TEXTS.values() if text in caplog.text]


def test_pairs_with_the_same_score_come_first_by_cosine_then_by_ids(workspace: Path) -> None:
    run(workspace, lambda _first, _second: 0.5)
    assert [(line["rule_a"], line["rule_b"]) for line in sorted_queue(workspace)] == [
        ("a-1", "b-1"),
        ("a-1", "c-1"),
        ("a-2", "c-1"),
    ]
