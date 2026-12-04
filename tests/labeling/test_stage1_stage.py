import json
import logging
from pathlib import Path

import polars as pl
import pytest

from banhammer.labeling import (
    Budget,
    BudgetExceededError,
    CallCache,
    JudgeClient,
    ShuffleSeeder,
    Stage1InputError,
    Stage1Labeler,
    Stage1Provenance,
    Stage1Settings,
    Stage1Stage,
    Stage1Store,
)
from banhammer.messages import MessageSchemaError
from judge_double import MODEL, REVISION, FakeJudgeBackend, judge_model, labeling_settings
from stage1_double import (
    PROMPT_HASH,
    PROMPT_VERSION,
    alpha_ruleset,
    backend_answering,
    beta_ruleset,
    messages_frame,
    pairs_frame,
    stage1_answer,
    stage1_prompt,
)

PASS = stage1_answer([], "V0", 0, 0.95)
MILD = stage1_answer(["alpha-01"], "V1", 1, 0.9)
UNSURE = stage1_answer(["alpha-02"], "V1", 1, 0.5)
TIMEOUT = stage1_answer(["alpha-02"], "V2", 2, 0.99)
FLAGGED = stage1_answer(["alpha-03"], "V1", 1, 0.99)
ANSWERS = {"<t1>": PASS, "<t2>": MILD, "<t3>": UNSURE, "<t4>": TIMEOUT, "<t5>": FLAGGED}
TEXTS = {f"m{n}": f"<t{n}>" for n in range(1, 7)}
PAIRS = pairs_frame(
    [
        {"pair_id": "alpha|m1", "fold": 1, "parent_text": "<parent one>"},
        {"pair_id": "alpha|m1", "fold": 2, "parent_text": "<parent one>"},
        {"pair_id": "alpha|m2", "fold": 1},
        {"pair_id": "alpha|m3", "fold": 2},
        {"pair_id": "alpha|m4", "fold": 1},
        {"pair_id": "alpha|m5", "fold": 3},
        {"pair_id": "beta|m6", "fold": 1, "language": "es"},
    ]
)


def settings_of() -> Stage1Settings:
    return Stage1Settings(
        output_dir=Path("out"),
        prompts_dir=Path("prompts"),
        max_calls=100,
        stage2_confidence=0.8,
        parent_max_characters=40,
        allow_placeholder_examples=True,
    )


def stage_for(
    tmp_path: Path,
    backend: FakeJudgeBackend,
    *,
    limit: int = 100,
    share: float = 1.0,
    placeholder: bool = True,
) -> tuple[Stage1Stage, Stage1Store, CallCache]:
    labeling = labeling_settings(tmp_path, max_calls=limit)
    cache = CallCache(labeling.cache_dir / "verdict.jsonl")
    budget = Budget(limit, cache.cost_of(MODEL, REVISION, PROMPT_VERSION))
    judge = JudgeClient(backend, cache, budget, labeling)
    labeler = Stage1Labeler(judge, stage1_prompt(), ShuffleSeeder(5), 100, share)
    store = Stage1Store(tmp_path / "out")
    provenance = Stage1Provenance(
        judge=judge_model(),
        stage1=settings_of(),
        examples_are_placeholders=placeholder,
        prompt_version=PROMPT_VERSION,
        prompt_hash=PROMPT_HASH,
    )
    rulesets = (alpha_ruleset(), beta_ruleset())
    return Stage1Stage(labeler, store, provenance, rulesets), store, cache


def test_a_run_labels_every_pair_once_and_writes_labels_and_metrics(tmp_path: Path) -> None:
    backend = backend_answering(ANSWERS, PASS)
    stage, store, cache = stage_for(tmp_path, backend)
    metrics = stage.run(PAIRS, messages_frame(TEXTS))
    cache.close()
    assert len(backend.requests) == 6
    labels = store.read_labels()
    assert labels.columns == [
        "pair_id",
        "rule_ids",
        "verdict",
        "severity",
        "confidence",
        "discretion_used",
        "answer_source",
        "prompt_version",
        "prompt_hash",
        "model",
        "revision",
        "shuffle_seed",
        "needs_stage2",
    ]
    assert labels["pair_id"].to_list() == [
        "alpha|m1",
        "alpha|m2",
        "alpha|m3",
        "alpha|m4",
        "alpha|m5",
        "beta|m6",
    ]
    assert labels["verdict"].to_list() == ["V0", "V1", "V1", "V2", "V1", "V0"]
    assert set(labels["prompt_version"]) == {PROMPT_VERSION}
    assert set(labels["prompt_hash"]) == {PROMPT_HASH}
    assert f"verdict-v1+{PROMPT_HASH}" == PROMPT_VERSION
    assert (set(labels["model"]), set(labels["revision"])) == ({MODEL}, {REVISION})
    assert labels["needs_stage2"].to_list() == [False, False, True, True, True, False]
    assert metrics.pairs == 6
    assert store.read_metrics() == metrics


def test_the_metrics_report_the_trigger_rate_overall_by_language_and_by_verdict(
    tmp_path: Path,
) -> None:
    stage, _, cache = stage_for(tmp_path, backend_answering(ANSWERS, PASS))
    stage.run(PAIRS, messages_frame(TEXTS))
    cache.close()
    document = json.loads((tmp_path / "out" / "stage1_metrics.json").read_text("utf-8"))
    triggers = document["triggers"]
    assert triggers["overall"] == {"pairs": 6, "triggered": 3, "rate": 0.5}
    assert triggers["by_language"]["en"] == {"pairs": 5, "triggered": 3, "rate": 0.6}
    assert triggers["by_language"]["es"] == {"pairs": 1, "triggered": 0, "rate": 0.0}
    assert triggers["by_verdict"]["V0"] == {"pairs": 2, "triggered": 0, "rate": 0.0}
    assert triggers["by_verdict"]["V1"] == {
        "pairs": 3,
        "triggered": 2,
        "rate": pytest.approx(2 / 3),
    }
    assert triggers["by_verdict"]["V2"] == {"pairs": 1, "triggered": 1, "rate": 1.0}
    assert document["answered_by_judge"] == 6
    assert document["answered_from_cache"] == 0
    assert document["stage1"]["stage2_confidence"] == 0.8
    assert document["examples_are_placeholders"] is True


def test_the_pairs_of_several_folds_are_labelled_once_with_the_parent_of_the_pair(
    tmp_path: Path,
) -> None:
    backend = backend_answering(ANSWERS, PASS)
    stage, _, cache = stage_for(tmp_path, backend)
    stage.run(PAIRS, messages_frame(TEXTS))
    cache.close()
    first = backend.requests[0]
    assert first.user.count('"\\u003cparent one\\u003e"') == 1
    assert len(backend.requests) == PAIRS["pair_id"].n_unique()


def test_a_pair_the_judge_could_not_answer_is_kept_and_goes_to_stage_two(tmp_path: Path) -> None:
    backend = backend_answering({"<t2>": "not json"}, PASS)
    stage, store, cache = stage_for(tmp_path, backend)
    metrics = stage.run(PAIRS, messages_frame(TEXTS))
    cache.close()
    labels = store.read_labels().filter(pl.col("pair_id") == "alpha|m2")
    assert labels["verdict"].to_list() == [None]
    assert labels["needs_stage2"].to_list() == [True]
    assert labels["answer_source"].to_list() == ["exhausted"]
    assert metrics.unanswered_exhausted == 1
    assert metrics.triggers.by_verdict["unanswered"].triggered == 1


def test_a_pair_whose_message_is_not_in_the_pool_stops_the_run_before_any_call(
    tmp_path: Path,
) -> None:
    backend = backend_answering(ANSWERS, PASS)
    stage, _, cache = stage_for(tmp_path, backend)
    with pytest.raises(Stage1InputError, match="1 pair"):
        stage.run(PAIRS, messages_frame({k: v for k, v in TEXTS.items() if k != "m4"}))
    cache.close()
    assert backend.requests == []
    assert not (tmp_path / "out").exists()


def test_a_second_run_is_served_by_the_cache_and_counts_it(tmp_path: Path) -> None:
    stage, _, cache = stage_for(tmp_path, backend_answering(ANSWERS, PASS))
    stage.run(PAIRS, messages_frame(TEXTS))
    cache.close()
    backend = backend_answering(ANSWERS, MILD)
    again, _, cache = stage_for(tmp_path, backend)
    metrics = again.run(PAIRS, messages_frame(TEXTS))
    cache.close()
    assert backend.requests == []
    assert (metrics.answered_from_cache, metrics.answered_by_judge) == (6, 0)
    assert (metrics.calls_this_run, metrics.cache_calls_total) == (0.0, 6.0)


def test_nothing_is_written_when_the_run_stops_and_logs_hold_counts_only(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    stage, _, cache = stage_for(tmp_path, backend_answering(ANSWERS, PASS), limit=3)
    with pytest.raises(BudgetExceededError):
        stage.run(PAIRS, messages_frame(TEXTS))
    cache.close()
    assert not (tmp_path / "out").exists()
    stage, _, cache = stage_for(tmp_path, backend_answering(ANSWERS, PASS))
    stage.run(PAIRS, messages_frame(TEXTS))
    cache.close()
    assert not [text for text in [*TEXTS.values(), "<parent one>"] if text in caplog.text]
    assert "6 pairs" in caplog.text


def test_a_labels_file_that_breaks_its_schema_is_never_written(tmp_path: Path) -> None:
    store = Stage1Store(tmp_path / "out")
    bad = pl.DataFrame({"pair_id": ["a|b"]})
    with pytest.raises(MessageSchemaError):
        store.write_labels(bad)
    assert not (tmp_path / "out" / "stage1_labels.parquet").exists()


def test_the_metrics_report_where_the_cited_primary_rule_sits_in_its_ruleset(
    tmp_path: Path,
) -> None:
    stage, _, cache = stage_for(tmp_path, backend_answering(ANSWERS, PASS))
    stage.run(PAIRS, messages_frame(TEXTS))
    cache.close()
    document = json.loads((tmp_path / "out" / "stage1_metrics.json").read_text("utf-8"))
    bias = document["position_bias"]
    assert bias["overall"]["cited"] == 4
    assert bias["overall"]["mean"] == pytest.approx(0.5)
    assert set(bias["by_verdict"]) == {"V1", "V2"}
    assert bias["by_verdict"]["V1"]["cited"] == 3
    assert set(bias["by_ruleset"]) == {"alpha"}
    assert len(bias["overall"]["expected"]) == len(bias["overall"]["observed"])
    assert "alpha-0" not in json.dumps(bias)
