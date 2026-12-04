import json
import math
from pathlib import Path

import polars as pl
import pytest

from banhammer.core.constants import Verdict
from banhammer.labeling import (
    AnswerSource,
    Budget,
    BudgetExceededError,
    CallCache,
    ConfidenceSource,
    HitVariant,
    JudgeClient,
    JudgeRejectedError,
    ShuffleSeeder,
    TwoStepJudge,
    VerdictItem,
    stage2_trigger,
)
from judge_double import MODEL, REVISION, FakeJudgeBackend, generated_token, labeling_settings
from stage1_double import (
    ALPHA_IDS,
    PROMPT_VERSION,
    EvidenceBackend,
    is_hit_request,
    rule_of,
    stage1_prompt,
    target_of,
    two_step_backend,
    verdict_answer,
)

THRESHOLD = 0.5
CONCURRENCY = 1
SEEDER = ShuffleSeeder(5)
ITEM = VerdictItem(pair_id="alpha|m1", ruleset_id="alpha", parent="<parent>", message="<t1>")
MILD = verdict_answer("V1", 1, ["alpha-01"])


def judge_for(
    tmp_path: Path,
    backend: FakeJudgeBackend | EvidenceBackend,
    *,
    limit: int = 100,
    variant: HitVariant = HitVariant.PLAIN,
) -> tuple[TwoStepJudge, CallCache]:
    settings = labeling_settings(tmp_path, max_calls=limit)
    cache = CallCache(settings.cache_dir / "calls.jsonl")
    prompt = stage1_prompt(variant=variant)
    client = JudgeClient(
        backend,
        cache,
        Budget(limit, cache.cost_of(MODEL, REVISION, prompt.prompt_version)),
        settings,
    )
    return TwoStepJudge(client, prompt, SEEDER, THRESHOLD, CONCURRENCY), cache


def hit_on(*rules: str, p_yes: float = 0.9, otherwise: float = 0.1):
    return lambda _target, rule_id: p_yes if rule_id in rules else otherwise


def test_a_pair_with_no_hit_is_a_pass_with_the_confidence_one_minus_the_best_p_yes(
    tmp_path: Path,
) -> None:
    probabilities = {"alpha-01": 0.1, "alpha-02": 0.3, "alpha-03": 0.2}
    backend = two_step_backend(lambda _target, rule: probabilities[rule])
    judge, cache = judge_for(tmp_path, backend)
    outcome = judge.judge(ITEM)
    cache.close()
    assert outcome.answer is not None
    assert (outcome.answer.verdict, outcome.answer.severity) == (Verdict.V0, 0)
    assert (outcome.answer.rule_ids, outcome.answer.discretion_used) == ((), False)
    assert outcome.confidence == pytest.approx(0.7)
    assert outcome.max_p_yes == pytest.approx(0.3)
    assert outcome.hits == ()
    assert [rule_of(request) for request in backend.requests] == list(ALPHA_IDS)
    assert outcome.source is AnswerSource.JUDGE


def test_p_yes_is_read_from_the_logprobs_of_the_answer_not_from_its_text() -> None:
    backend = two_step_backend(hit_on("alpha-02", p_yes=0.8, otherwise=0.3))
    request = stage1_prompt().hit.request(ITEM, "alpha-02")
    completion = backend.complete(request)
    assert json.loads(completion.content) == {"verdict": "yes"}
    assert [t.token for t in completion.token_logprobs][3] == "yes"
    assert math.exp(completion.token_logprobs[3].logprob) == pytest.approx(0.8)


def test_a_pair_with_a_hit_is_asked_the_verdict_on_the_hit_rules_only(tmp_path: Path) -> None:
    backend = two_step_backend(hit_on("alpha-01", "alpha-03"), default=MILD)
    judge, cache = judge_for(tmp_path, backend)
    outcome = judge.judge(ITEM)
    cache.close()
    detector, verdict = backend.requests[:3], backend.requests[3:]
    assert all(is_hit_request(request) for request in detector)
    assert [is_hit_request(request) for request in verdict] == [False]
    schema = json.dumps(verdict[0].response_schema)
    assert "alpha-01" in schema
    assert "alpha-03" in schema
    assert "alpha-02" not in schema
    assert [(hit.rule_id, round(hit.p_yes, 6)) for hit in outcome.hits or ()] == [
        ("alpha-01", 0.9),
        ("alpha-03", 0.9),
    ]
    assert outcome.max_p_yes == pytest.approx(0.9)


def test_the_confidence_of_a_hit_pair_is_the_probability_of_its_verdict_token(
    tmp_path: Path,
) -> None:
    backend = two_step_backend(hit_on("alpha-01"), default=MILD, confidence=0.62)
    judge, cache = judge_for(tmp_path, backend)
    outcome = judge.judge(ITEM)
    cache.close()
    assert outcome.answer is not None
    assert (outcome.answer.verdict, outcome.answer.rule_ids) == (Verdict.V1, ("alpha-01",))
    assert outcome.confidence == pytest.approx(0.62)


def test_the_verdict_step_may_override_the_hits_with_a_pass(tmp_path: Path) -> None:
    passed = verdict_answer("V0", 0, [])
    backend = two_step_backend(hit_on("alpha-02"), default=passed, confidence=0.8)
    judge, cache = judge_for(tmp_path, backend)
    outcome = judge.judge(ITEM)
    cache.close()
    assert outcome.answer is not None
    assert (outcome.answer.verdict, outcome.answer.rule_ids) == (Verdict.V0, ())
    assert [hit.rule_id for hit in outcome.hits or ()] == ["alpha-02"]
    assert outcome.confidence == pytest.approx(0.1)
    assert outcome.confidence_source is ConfidenceSource.VERDICT


@pytest.mark.parametrize(("p_yes", "is_hit"), [(0.5, True), (0.4999, False), (0.5001, True)])
def test_a_rule_is_a_hit_from_the_threshold_up(tmp_path: Path, p_yes: float, is_hit: bool) -> None:
    cited = verdict_answer("V1", 1, ["alpha-02"])
    backend = two_step_backend(lambda _t, rule: p_yes if rule == "alpha-02" else 0.0, default=cited)
    judge, cache = judge_for(tmp_path, backend)
    outcome = judge.judge(ITEM)
    cache.close()
    assert bool(outcome.hits) is is_hit


def test_the_calls_of_a_pair_share_the_long_prefix_and_the_shuffle_seed_is_stored(
    tmp_path: Path,
) -> None:
    backend = two_step_backend(hit_on("alpha-01", "alpha-02"), default=MILD)
    judge, cache = judge_for(tmp_path, backend)
    outcome = judge.judge(ITEM)
    cache.close()
    detector = backend.requests[:3]
    assert len({request.system for request in detector}) == 1
    heads = {request.user.split("Rule to check:")[0] for request in detector}
    assert len(heads) == 1
    assert outcome.shuffle_seed == SEEDER.seed("alpha|m1")
    assert all(request.prompt_version == PROMPT_VERSION for request in backend.requests)


def test_a_second_run_is_served_by_the_cache_and_asks_the_judge_nothing(tmp_path: Path) -> None:
    first, cache = judge_for(tmp_path, two_step_backend(hit_on("alpha-01"), default=MILD))
    expected = first.judge(ITEM)
    cache.close()
    backend = two_step_backend(hit_on("alpha-02"), default=verdict_answer("V3", 3, ["alpha-02"]))
    second, cache = judge_for(tmp_path, backend)
    again = second.judge(ITEM)
    cache.close()
    assert backend.requests == []
    assert again.source is AnswerSource.CACHE
    assert again.answer is not None
    assert expected.answer is not None
    assert again.answer.model_dump() == expected.answer.model_dump()
    assert again.hits == expected.hits


def test_a_pair_that_is_partly_cached_counts_as_judged(tmp_path: Path) -> None:
    first, cache = judge_for(
        tmp_path, two_step_backend(hit_on("alpha-01"), default=MILD), limit=len(ALPHA_IDS)
    )
    with pytest.raises(BudgetExceededError):
        first.judge(ITEM)
    cache.close()
    second, cache = judge_for(tmp_path, two_step_backend(hit_on("alpha-01"), default=MILD))
    outcome = second.judge(ITEM)
    cache.close()
    assert outcome.source is AnswerSource.JUDGE
    assert second.usage.calls_this_run == 1


def test_a_refused_detector_call_leaves_the_pair_refused_and_asks_no_more_rules(
    tmp_path: Path,
) -> None:
    def respond(request: object) -> str:
        raise JudgeRejectedError("judge refused the input with status 413")

    backend = FakeJudgeBackend(respond)
    judge, cache = judge_for(tmp_path, backend)
    outcome = judge.judge(ITEM)
    cache.close()
    assert outcome.source is AnswerSource.REJECTED
    assert (outcome.answer, outcome.confidence, outcome.max_p_yes, outcome.hits) == (
        None,
        None,
        None,
        None,
    )
    assert len(backend.requests) == 1


def test_an_unusable_detector_answer_exhausts_the_pair_and_asks_no_more_rules(
    tmp_path: Path,
) -> None:
    backend = FakeJudgeBackend(lambda _request: "not json")
    judge, cache = judge_for(tmp_path, backend)
    outcome = judge.judge(ITEM)
    cache.close()
    assert outcome.source is AnswerSource.EXHAUSTED
    assert outcome.answer is None
    assert len(backend.requests) == 3


def test_an_unusable_verdict_answer_exhausts_the_pair_and_keeps_nothing(tmp_path: Path) -> None:
    backend = two_step_backend(hit_on("alpha-01"), default="not json")
    judge, cache = judge_for(tmp_path, backend)
    outcome = judge.judge(ITEM)
    cache.close()
    assert outcome.source is AnswerSource.EXHAUSTED
    assert (outcome.answer, outcome.hits, outcome.max_p_yes) == (None, None, None)


def test_a_citation_of_a_rule_the_detector_did_not_flag_exhausts_the_pair(tmp_path: Path) -> None:
    foreign = verdict_answer("V1", 1, ["alpha-02"])
    judge, cache = judge_for(tmp_path, two_step_backend(hit_on("alpha-01"), default=foreign))
    outcome = judge.judge(ITEM)
    cache.close()
    assert outcome.source is AnswerSource.EXHAUSTED
    assert outcome.answer is None


def test_an_answer_whose_logprobs_disagree_with_its_text_exhausts_the_pair(tmp_path: Path) -> None:
    def respond(request: object) -> str:
        return json.dumps({"verdict": "yes"})

    def tokens(request: object) -> tuple:  # type: ignore[type-arg]
        return (
            generated_token('{"verdict": "'),
            generated_token("no", -0.1, (("no", -0.1), ("yes", -2.0))),
        )

    judge, cache = judge_for(tmp_path, FakeJudgeBackend(respond, tokens=tokens))
    outcome = judge.judge(ITEM)
    cache.close()
    assert outcome.source is AnswerSource.EXHAUSTED


def test_an_answer_without_logprobs_exhausts_the_pair(tmp_path: Path) -> None:
    judge, cache = judge_for(
        tmp_path, FakeJudgeBackend(lambda _request: json.dumps({"verdict": "no"}))
    )
    assert judge.judge(ITEM).source is AnswerSource.EXHAUSTED
    cache.close()


def test_the_budget_stop_is_not_caught_and_keeps_what_was_paid_for(tmp_path: Path) -> None:
    judge, cache = judge_for(tmp_path, two_step_backend(hit_on()), limit=2)
    with pytest.raises(BudgetExceededError):
        judge.judge(ITEM)
    assert len(cache) == 2
    cache.close()


def test_the_usage_is_what_the_client_reports(tmp_path: Path) -> None:
    judge, cache = judge_for(tmp_path, two_step_backend(hit_on()))
    judge.judge(ITEM)
    cache.close()
    assert judge.usage.calls_this_run == 3
    assert target_of(stage1_prompt().hit.request(ITEM, "alpha-01")) == "<t1>"


def test_a_borderline_hit_with_a_confident_verdict_has_the_confidence_of_the_hit(
    tmp_path: Path,
) -> None:
    cited = verdict_answer("V1", 1, ["alpha-01"])
    backend = two_step_backend(lambda _t, rule: 0.52 if rule == "alpha-01" else 0.0, default=cited)
    judge, cache = judge_for(tmp_path, backend)
    outcome = judge.judge(ITEM)
    cache.close()
    assert outcome.confidence == pytest.approx(0.52)
    assert outcome.confidence_source is ConfidenceSource.VERDICT
    labels = pl.DataFrame(
        {"rule_ids": [["alpha-01"]], "verdict": ["V1"], "confidence": [outcome.confidence]}
    )
    assert stage2_trigger(labels, [], 0.8).to_list() == [True]


def test_the_confidence_is_the_lowest_of_the_verdict_token_and_the_cited_rules_only(
    tmp_path: Path,
) -> None:
    cited = verdict_answer("V1", 1, ["alpha-01"])
    p_yes = {"alpha-01": 0.95, "alpha-02": 0.55, "alpha-03": 0.0}
    backend = two_step_backend(lambda _t, rule: p_yes[rule], default=cited, confidence=0.9)
    judge, cache = judge_for(tmp_path, backend)
    outcome = judge.judge(ITEM)
    cache.close()
    assert outcome.confidence == pytest.approx(0.9)


def test_an_unsure_verdict_token_lowers_the_confidence_below_a_sure_hit(tmp_path: Path) -> None:
    cited = verdict_answer("V1", 1, ["alpha-01"])
    backend = two_step_backend(hit_on("alpha-01"), default=cited, confidence=0.6)
    judge, cache = judge_for(tmp_path, backend)
    outcome = judge.judge(ITEM)
    cache.close()
    assert outcome.confidence == pytest.approx(0.6)


def test_a_pass_with_no_hit_says_so_in_the_confidence_source(tmp_path: Path) -> None:
    judge, cache = judge_for(tmp_path, two_step_backend(lambda _t, _r: 0.1))
    outcome = judge.judge(ITEM)
    cache.close()
    assert outcome.confidence_source is ConfidenceSource.NO_HIT
    assert outcome.confidence == pytest.approx(0.9)


def test_the_evidence_variant_reads_p_yes_from_the_verdict_token_after_the_quote(
    tmp_path: Path,
) -> None:
    probabilities = {"alpha-01": 0.2, "alpha-02": 0.97, "alpha-03": 0.4}
    backend = EvidenceBackend(
        two_step_backend(
            lambda _target, rule: probabilities[rule],
            {"<t1>": verdict_answer("V1", 1, ["alpha-02"])},
        ),
        lambda _target, rule: "buy now" if probabilities[rule] > 0.5 else "",
    )
    judge, _ = judge_for(tmp_path, backend, variant=HitVariant.EVIDENCE)
    outcome = judge.judge(ITEM)
    assert [(hit.rule_id, hit.p_yes) for hit in outcome.hits or ()] == [
        ("alpha-02", pytest.approx(0.97))
    ]
    assert outcome.max_p_yes == pytest.approx(0.97)
    hit_requests = [r for r in backend.requests if is_hit_request(r)]
    assert len(hit_requests) == len(ALPHA_IDS)
    assert all(r.response_schema["required"] == ["evidence", "verdict"] for r in hit_requests)


def test_a_quote_that_spells_the_verdict_key_does_not_move_the_reading(tmp_path: Path) -> None:
    quote = 'he wrote "verdict":"yes" and nothing else'
    backend = EvidenceBackend(two_step_backend(lambda _target, _rule: 0.05), lambda _t, _r: quote)
    judge, _ = judge_for(tmp_path, backend, variant=HitVariant.EVIDENCE)
    outcome = judge.judge(ITEM)
    assert outcome.hits == ()
    assert outcome.max_p_yes == pytest.approx(0.05)


def test_the_two_variants_keep_separate_cache_entries_and_budgets(tmp_path: Path) -> None:
    plain_backend = two_step_backend(lambda _target, _rule: 0.1)
    plain, cache = judge_for(tmp_path, plain_backend)
    plain.judge(ITEM)
    cache.close()
    evidence_backend = EvidenceBackend(
        two_step_backend(lambda _target, _rule: 0.1), lambda _t, _r: ""
    )
    evidence, cache = judge_for(tmp_path, evidence_backend, variant=HitVariant.EVIDENCE)
    evidence.judge(ITEM)
    assert len(evidence_backend.requests) == len(ALPHA_IDS)
    assert len(cache) == 2 * len(ALPHA_IDS)
    assert cache.cost_of(
        MODEL, REVISION, stage1_prompt(variant=HitVariant.EVIDENCE).prompt_version
    ) == (len(ALPHA_IDS))
