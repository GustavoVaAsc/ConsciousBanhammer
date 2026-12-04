from pathlib import Path

import polars as pl
import pytest

from banhammer.labeling import (
    Budget,
    BudgetExceededError,
    CallCache,
    InvalidShareError,
    InvalidStreakError,
    JudgeClient,
    ShuffleSeeder,
    Stage1Labeler,
    TwoStepJudge,
)
from judge_double import MODEL, REVISION, FakeJudgeBackend, labeling_settings
from stage1_double import (
    PROMPT_VERSION,
    is_hit_request,
    rule_of,
    stage1_prompt,
    target_of,
    two_step_backend,
    verdict_answer,
)

THRESHOLD = 0.5
CONCURRENCY = 1
MILD = verdict_answer("V1", 2, ["alpha-01", "alpha-02"], discretion_used=True)
ITEMS = pl.DataFrame(
    {
        "pair_id": ["beta|m4", "alpha|m2", "alpha|m1", "alpha|m3"],
        "ruleset_id": ["beta", "alpha", "alpha", "alpha"],
        "parent_text": [None, "<parent>", None, None],
        "text": ["<t4>", "<t2>", "<t1>", "<t3>"],
    }
)
RULES_OF_T2 = {"alpha-01": 0.9, "alpha-02": 0.7, "alpha-03": 0.2}


def p_yes(target: str, rule_id: str) -> float:
    return RULES_OF_T2[rule_id] if target == "<t2>" else 0.1


def labeler_for(
    tmp_path: Path,
    backend: FakeJudgeBackend,
    *,
    limit: int = 100,
    streak: int = 100,
    share: float = 1.0,
) -> tuple[Stage1Labeler, CallCache]:
    settings = labeling_settings(tmp_path, max_calls=limit)
    cache = CallCache(settings.cache_dir / "calls.jsonl")
    client = JudgeClient(
        backend, cache, Budget(limit, cache.cost_of(MODEL, REVISION, PROMPT_VERSION)), settings
    )
    judge = TwoStepJudge(client, stage1_prompt(), ShuffleSeeder(5), THRESHOLD, CONCURRENCY)
    return Stage1Labeler(judge, streak, share), cache


def test_the_pairs_are_labelled_in_ruleset_order_with_the_stored_shuffle_seed(
    tmp_path: Path,
) -> None:
    backend = two_step_backend(p_yes, {"<t2>": MILD}, confidence=0.75)
    labeler, cache = labeler_for(tmp_path, backend)
    labelled = labeler.label(ITEMS)
    cache.close()
    assert labelled["pair_id"].to_list() == ["alpha|m1", "alpha|m2", "alpha|m3", "beta|m4"]
    assert labelled["verdict"].to_list() == ["V0", "V1", "V0", "V0"]
    assert labelled["rule_ids"].to_list() == [[], ["alpha-01", "alpha-02"], [], []]
    assert labelled["severity"].to_list() == [0, 2, 0, 0]
    assert labelled["confidence"].to_list() == pytest.approx([0.9, 0.7, 0.9, 0.9])
    assert labelled["confidence_source"].to_list() == ["no_hit", "verdict", "no_hit", "no_hit"]
    assert labelled["discretion_used"].to_list() == [False, True, False, False]
    assert labelled["max_p_yes"].to_list() == pytest.approx([0.1, 0.9, 0.1, 0.1])
    assert labelled["answer_source"].to_list() == ["judge"] * 4
    assert labelled["shuffle_seed"].to_list() == [
        ShuffleSeeder(5).seed(pair) for pair in labelled["pair_id"]
    ]


def test_the_hit_rules_column_holds_the_rule_id_and_p_yes_of_each_hit(tmp_path: Path) -> None:
    labeler, cache = labeler_for(tmp_path, two_step_backend(p_yes, {"<t2>": MILD}))
    labelled = labeler.label(ITEMS)
    cache.close()
    hits = labelled["hit_rules"].to_list()
    assert hits[0] == []
    assert [(hit["rule_id"], round(hit["p_yes"], 6)) for hit in hits[1]] == [
        ("alpha-01", 0.9),
        ("alpha-02", 0.7),
    ]
    assert labelled.schema["hit_rules"] == pl.List(
        pl.Struct({"rule_id": pl.String, "p_yes": pl.Float64})
    )


def test_every_rule_of_a_pair_is_asked_before_its_verdict_and_pairs_go_in_ruleset_order(
    tmp_path: Path,
) -> None:
    backend = two_step_backend(p_yes, {"<t2>": MILD})
    labeler, cache = labeler_for(tmp_path, backend)
    labeler.label(ITEMS)
    cache.close()
    asked = [
        (target_of(request), rule_of(request) if is_hit_request(request) else "verdict")
        for request in backend.requests
    ]
    assert asked == [
        *[("<t1>", rule) for rule in ("alpha-01", "alpha-02", "alpha-03")],
        *[("<t2>", rule) for rule in ("alpha-01", "alpha-02", "alpha-03", "verdict")],
        *[("<t3>", rule) for rule in ("alpha-01", "alpha-02", "alpha-03")],
        *[("<t4>", rule) for rule in ("beta-01", "beta-02")],
    ]


def test_a_second_run_is_served_by_the_cache_and_asks_the_judge_nothing(tmp_path: Path) -> None:
    first, cache = labeler_for(tmp_path, two_step_backend(p_yes, {"<t2>": MILD}))
    first.label(ITEMS)
    cache.close()
    backend = two_step_backend(lambda _t, _r: 0.0)
    second, cache = labeler_for(tmp_path, backend)
    again = second.label(ITEMS)
    cache.close()
    assert backend.requests == []
    assert set(again["answer_source"]) == {"cache"}
    assert again["verdict"].to_list() == ["V0", "V1", "V0", "V0"]


def test_the_prompt_prefix_of_the_pairs_of_one_ruleset_is_shared_by_the_verdict_step(
    tmp_path: Path,
) -> None:
    backend = two_step_backend(lambda _t, _r: 0.9)
    labeler, cache = labeler_for(tmp_path, backend)
    labeler.label(ITEMS)
    cache.close()
    verdicts = [request for request in backend.requests if not is_hit_request(request)]
    systems = [request.system for request in verdicts]
    assert len(set(systems[:3])) == 1
    assert systems[3] != systems[0]


@pytest.mark.parametrize(
    "answer",
    [
        verdict_answer("V1", 3, ["alpha-01"]),
        verdict_answer("V0", 1, []),
        verdict_answer("V1", 1, ["beta-01"]),
        verdict_answer("V1", 1, ["gamma-01"]),
        verdict_answer("V1", 1, ["alpha-02"]),
        "not json",
    ],
)
def test_an_unknown_rule_an_off_grid_pair_a_rule_not_flagged_or_garbage_leaves_the_pair_unanswered(
    tmp_path: Path, answer: str
) -> None:
    backend = two_step_backend(
        lambda target, rule: 0.9 if rule == "alpha-01" else 0.0, {"<t1>": answer}
    )
    labeler, cache = labeler_for(tmp_path, backend)
    labelled = labeler.label(ITEMS)
    cache.close()
    row = labelled.row(0, named=True)
    assert row["pair_id"] == "alpha|m1"
    assert (row["verdict"], row["rule_ids"], row["severity"], row["confidence"]) == (
        None,
        None,
        None,
        None,
    )
    assert (row["max_p_yes"], row["hit_rules"]) == (None, None)
    assert row["answer_source"] == "exhausted"
    assert labelled["verdict"].null_count() == 1


def test_a_refused_pair_is_kept_with_null_fields_and_the_run_goes_on(tmp_path: Path) -> None:
    labeler, cache = labeler_for(tmp_path, two_step_backend(p_yes, failing={"<t2>": "refused"}))
    labelled = labeler.label(ITEMS)
    cache.close()
    assert labelled["answer_source"].to_list() == ["judge", "rejected", "judge", "judge"]
    assert labelled["verdict"].to_list() == ["V0", None, "V0", "V0"]


def test_too_many_unanswered_pairs_in_a_row_stop_the_run(tmp_path: Path) -> None:
    backend = two_step_backend(
        p_yes, failing=dict.fromkeys(("<t1>", "<t2>", "<t3>", "<t4>"), "garbled")
    )
    labeler, cache = labeler_for(tmp_path, backend, streak=2, share=1.0)
    with pytest.raises(InvalidStreakError, match="2 pairs in a row"):
        labeler.label(ITEMS)
    cache.close()


def test_too_large_a_share_of_unanswered_pairs_stops_the_run(tmp_path: Path) -> None:
    labeler, cache = labeler_for(
        tmp_path, two_step_backend(p_yes, failing={"<t1>": "garbled"}), share=0.0
    )
    with pytest.raises(InvalidShareError, match="1 of 4 pairs"):
        labeler.label(ITEMS)
    cache.close()


def test_the_budget_stop_keeps_what_was_paid_for(tmp_path: Path) -> None:
    labeler, cache = labeler_for(tmp_path, two_step_backend(lambda _t, _r: 0.1), limit=2)
    with pytest.raises(BudgetExceededError):
        labeler.label(ITEMS)
    assert len(cache) == 2
    cache.close()
