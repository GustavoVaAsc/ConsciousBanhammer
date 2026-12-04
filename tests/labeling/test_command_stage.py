import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from banhammer.labeling import (
    COMMAND_PROMPT_VERSION,
    Budget,
    BudgetExceededError,
    CallCache,
    CandidateRule,
    CommandClass,
    CommandClassifier,
    CommandPrompt,
    CommandProvenance,
    CommandSampler,
    CommandStage,
    CommandStore,
    CommandVerdict,
    InvalidShareError,
    InvalidStreakError,
    InvocationStripper,
    JudgeClient,
    JudgeRejectedError,
    JudgeTransientError,
)
from judge_double import (
    MODEL,
    REVISION,
    FakeJudgeBackend,
    answers_command_only_for,
    command_verdict,
    judge_model,
    labeling_settings,
    request_for,
)

TEXTS = ["!play one", "!play two", "?why though", "hello there", "/ban a", "> quoted", "!play one"]


def stage_for(
    tmp_path: Path,
    backend: FakeJudgeBackend,
    limit: float = 100,
    cache: CallCache | None = None,
    **overrides: object,
) -> tuple[CommandStage, CommandStore]:
    settings = labeling_settings(tmp_path, max_calls=int(limit), **overrides)
    cache = CallCache(settings.cache_dir / "calls.jsonl") if cache is None else cache
    budget = Budget(limit, cache.cost_of(MODEL, REVISION, COMMAND_PROMPT_VERSION))
    judge = JudgeClient(backend, cache, budget, settings)
    rule = CandidateRule(settings)
    classifier = CommandClassifier(
        judge,
        CommandPrompt(MODEL, REVISION),
        rule,
        settings.max_consecutive_invalid,
        settings.max_invalid_share,
    )
    store = CommandStore(settings.output_dir)
    sampler = CommandSampler(settings.sample_size, np.random.default_rng(3))
    provenance = CommandProvenance(judge=judge_model(), labeling=settings)
    return CommandStage(classifier, sampler, store, provenance, InvocationStripper(rule)), store


def cache_at(tmp_path: Path) -> CallCache:
    return CallCache(tmp_path / "cache" / "calls.jsonl")


def pool() -> pl.DataFrame:
    return pl.DataFrame({"message_id": [f"m{i}" for i in range(len(TEXTS))], "text": TEXTS})


def test_a_run_writes_flags_manifest_and_sample(tmp_path: Path) -> None:
    backend = FakeJudgeBackend(answers_command_only_for("!play one", "!play two", "/ban a"))
    stage, store = stage_for(tmp_path, backend)
    manifest = stage.run(pool())
    flags = store.read_flags()
    assert flags["message_id"].to_list() == [f"m{i}" for i in range(len(TEXTS))]
    only, none = "command_only", "not_command"
    assert flags["command_class"].to_list() == [only, only, none, none, only, none, only]
    assert store.read_manifest() == manifest
    assert (manifest.messages, manifest.candidates) == (7, 5)
    assert (
        manifest.candidates_command_only,
        manifest.candidates_command_with_content,
        manifest.candidates_not_command,
    ) == (4, 0, 1)
    assert (manifest.answered_by_judge, manifest.answered_from_cache) == (4, 1)
    assert (manifest.cache_calls_total, manifest.calls_this_run) == (4.0, 4.0)
    assert (manifest.invalid_rejected, manifest.invalid_exhausted) == (0, 0)
    assert manifest.prompt_version == COMMAND_PROMPT_VERSION
    assert manifest.judge == judge_model()
    sample_lines = (tmp_path / "out" / "command_sample.jsonl").read_text("utf-8").splitlines()
    assert manifest.sample_rows == len(sample_lines) == 3
    rows = [json.loads(line) for line in sample_lines]
    assert {row["message_id"]: row["text"] for row in rows}.items() <= dict(
        zip(flags["message_id"], TEXTS, strict=True)
    ).items()
    assert set(rows[0]) == {"message_id", "text", "command_class"}


def test_the_manifest_counts_the_candidates_of_each_class_and_the_sample_has_each_class(
    tmp_path: Path,
) -> None:
    def respond(request: object) -> str:
        user = request.user  # type: ignore[attr-defined]
        if "!play" in user:
            return command_verdict(CommandClass.COMMAND_ONLY)
        if "/ban" in user:
            return command_verdict(CommandClass.COMMAND_WITH_CONTENT)
        return command_verdict(CommandClass.NOT_COMMAND)

    stage, store = stage_for(tmp_path, FakeJudgeBackend(respond), sample_size=3)
    manifest = stage.run(pool())
    assert (
        manifest.candidates_command_only,
        manifest.candidates_command_with_content,
        manifest.candidates_not_command,
    ) == (3, 1, 1)
    sample = pl.read_ndjson(tmp_path / "out" / "command_sample.jsonl")
    assert sorted(sample["command_class"]) == sorted(member.value for member in CommandClass)
    assert store.read_flags()["command_class"].null_count() == 0


def test_the_manifest_holds_counts_and_parameters_but_no_message_text(tmp_path: Path) -> None:
    stage, _ = stage_for(tmp_path, FakeJudgeBackend(answers_command_only_for()))
    stage.run(pool())
    text = (tmp_path / "out" / "command_manifest.json").read_text("utf-8")
    assert not [message for message in TEXTS if message in text]


def test_a_second_run_over_the_warm_cache_repeats_the_flags_without_calls(tmp_path: Path) -> None:
    first_cache = cache_at(tmp_path)
    first_stage, first_store = stage_for(
        tmp_path, FakeJudgeBackend(answers_command_only_for("/ban a")), cache=first_cache
    )
    first_stage.run(pool())
    first_cache.close()
    first_flags = first_store.read_flags()
    backend = FakeJudgeBackend(
        answers_command_only_for(), ready=lambda: pytest.fail("judge needed")
    )
    second_stage, second_store = stage_for(tmp_path, backend)
    manifest = second_stage.run(pool())
    assert backend.requests == []
    assert manifest.answered_by_judge == 0
    assert manifest.answered_from_cache == 5
    second_flags = second_store.read_flags()
    assert second_flags["command_class"].to_list() == first_flags["command_class"].to_list()


def test_the_budget_stop_leaves_the_paid_calls_in_the_cache_and_writes_no_artifacts(
    tmp_path: Path,
) -> None:
    cache = cache_at(tmp_path)
    stage, _ = stage_for(
        tmp_path, FakeJudgeBackend(answers_command_only_for()), limit=2, cache=cache
    )
    with pytest.raises(BudgetExceededError):
        stage.run(pool())
    assert len(cache) == 2
    cache.close()
    assert not (tmp_path / "out").exists()
    resumed, store = stage_for(tmp_path, FakeJudgeBackend(answers_command_only_for()), limit=10)
    manifest = resumed.run(pool())
    assert manifest.answered_by_judge == 2
    assert (manifest.cache_calls_total, manifest.calls_this_run) == (4.0, 2.0)
    assert store.read_flags().height == len(TEXTS)


def test_no_text_reaches_the_log(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("DEBUG")
    stage, _ = stage_for(tmp_path, FakeJudgeBackend(answers_command_only_for("!play one")))
    stage.run(pool())
    assert caplog.records
    assert not [message for message in TEXTS if message in caplog.text]


def test_unanswerable_messages_are_counted_in_the_manifest_and_the_run_completes(
    tmp_path: Path,
) -> None:
    def respond(request: object) -> str:
        user = request.user  # type: ignore[attr-defined]
        if "!play two" in user:
            raise JudgeRejectedError("judge refused the call with status 400")
        if "/ban a" in user:
            raise JudgeTransientError("503")
        return command_verdict(
            CommandClass.COMMAND_ONLY if "!play one" in user else CommandClass.NOT_COMMAND
        )

    stage, store = stage_for(tmp_path, FakeJudgeBackend(respond))
    manifest = stage.run(pool())
    flags = store.read_flags()
    only, none = "command_only", "not_command"
    assert flags["command_class"].to_list() == [only, None, none, none, None, none, only]
    assert (manifest.invalid_rejected, manifest.invalid_exhausted) == (1, 1)
    assert (manifest.candidates_command_only, manifest.candidates_not_command) == (2, 1)
    assert manifest.candidates == 5


def test_the_manifest_is_written_last_so_its_presence_means_the_run_finished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage, _ = stage_for(tmp_path, FakeJudgeBackend(answers_command_only_for()))

    def fail(self: CommandStore, sample: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(CommandStore, "write_sample", fail)
    with pytest.raises(OSError, match="disk full"):
        stage.run(pool())
    assert not (tmp_path / "out" / "command_manifest.json").exists()


def test_the_budget_of_a_new_prompt_version_starts_from_zero(tmp_path: Path) -> None:
    cache = cache_at(tmp_path)
    old = request_for("!play one").model_copy(update={"prompt_version": "older"})
    JudgeClient(
        FakeJudgeBackend(answers_command_only_for()), cache, Budget(5), labeling_settings(tmp_path)
    ).ask(old, CommandVerdict)
    cache.close()
    stage, _ = stage_for(tmp_path, FakeJudgeBackend(answers_command_only_for()), limit=4)
    manifest = stage.run(pool())
    assert manifest.cache_calls_total == 4.0


def refusing_one_of_five(request: object) -> str:
    if "!play two" in request.user:  # type: ignore[attr-defined]
        raise JudgeRejectedError("judge refused the call with status 400")
    return command_verdict(CommandClass.COMMAND_ONLY)


def test_too_many_unanswered_candidates_fail_the_stage_before_anything_is_written(
    tmp_path: Path,
) -> None:
    stage, _ = stage_for(tmp_path, FakeJudgeBackend(refusing_one_of_five), max_invalid_share=0.1)
    with pytest.raises(InvalidShareError, match=r"1 of 5 candidates.*0\.1") as error:
        stage.run(pool())
    assert not [text for text in TEXTS if text in str(error.value)]
    assert not (tmp_path / "out").exists()


def test_a_share_at_the_limit_passes(tmp_path: Path) -> None:
    stage, store = stage_for(
        tmp_path, FakeJudgeBackend(refusing_one_of_five), max_invalid_share=0.2
    )
    assert stage.run(pool()).invalid_rejected == 1
    assert store.read_flags().height == len(TEXTS)


def test_the_paid_calls_of_a_failed_guard_stay_cached(tmp_path: Path) -> None:
    cache = cache_at(tmp_path)
    stage, _ = stage_for(
        tmp_path, FakeJudgeBackend(refusing_one_of_five), max_invalid_share=0.0, cache=cache
    )
    with pytest.raises(InvalidShareError):
        stage.run(pool())
    cache.close()
    assert len(cache_at(tmp_path)) == 1


def test_without_candidates_the_guard_is_skipped(tmp_path: Path) -> None:
    stage, store = stage_for(
        tmp_path, FakeJudgeBackend(answers_command_only_for()), max_invalid_share=0.0
    )
    manifest = stage.run(pl.DataFrame({"message_id": ["a"], "text": ["hello there"]}))
    assert manifest.candidates == 0
    assert store.read_flags().height == 1


def test_a_run_of_invalid_candidates_stops_the_stage_early_and_writes_nothing(
    tmp_path: Path,
) -> None:
    def broken(request: object) -> str:
        raise JudgeTransientError("503")

    backend = FakeJudgeBackend(broken)
    stage, _ = stage_for(tmp_path, backend, max_invalid_share=1.0, max_consecutive_invalid=2)
    texts = [f"!cmd{i}" for i in range(40)]
    with pytest.raises(InvalidStreakError):
        stage.run(pl.DataFrame({"message_id": [f"m{i}" for i in range(40)], "text": texts}))
    assert len(backend.requests) == 2 * labeling_settings().max_attempts
    assert not (tmp_path / "out").exists()


def test_transient_failures_of_the_run_are_in_the_manifest(tmp_path: Path) -> None:
    calls = {"count": 0}

    def flaky(request: object) -> str:
        calls["count"] += 1
        if calls["count"] == 1:
            raise JudgeTransientError("503")
        return command_verdict(CommandClass.COMMAND_ONLY)

    stage, _ = stage_for(tmp_path, FakeJudgeBackend(flaky))
    manifest = stage.run(pool())
    assert manifest.transient_failures_this_run == 1
    assert manifest.calls_this_run == 4.0


def test_the_texts_file_holds_the_kept_commands_without_their_invocation(tmp_path: Path) -> None:
    def respond(request: object) -> str:
        user = request.user  # type: ignore[attr-defined]
        if "/ban" in user:
            return command_verdict(CommandClass.COMMAND_WITH_CONTENT)
        return command_verdict(CommandClass.COMMAND_ONLY)

    stage, store = stage_for(tmp_path, FakeJudgeBackend(respond))
    stage.run(pool())
    assert store.read_texts().to_dict(as_series=False) == {
        "message_id": ["m4"],
        "text": ["a"],
        "invocation": ["/ban"],
    }


def test_a_kept_command_with_no_text_left_becomes_command_only(tmp_path: Path) -> None:
    backend = FakeJudgeBackend(lambda _: command_verdict(CommandClass.COMMAND_WITH_CONTENT))
    stage, store = stage_for(tmp_path, backend)
    messages = pl.DataFrame({"message_id": ["a", "b"], "text": ["!rep   ", "!rep thanks"]})
    manifest = stage.run(messages)
    flags = store.read_flags()
    assert flags["command_class"].to_list() == ["command_only", "command_with_content"]
    assert flags["answer_source"].to_list() == ["judge", "judge"]
    assert store.read_texts()["message_id"].to_list() == ["b"]
    assert (manifest.candidates_command_only, manifest.candidates_command_with_content) == (1, 1)
    assert manifest.candidates_emptied == 1
    assert manifest.answered_by_judge == 2
