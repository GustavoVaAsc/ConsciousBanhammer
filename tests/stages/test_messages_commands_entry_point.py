import json
import logging
from pathlib import Path
from typing import Any

import httpx2
import polars as pl
import pytest
import yaml

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.core.errors import SettingsError
from banhammer.labeling import (
    API_KEY_VARIABLE,
    BudgetExceededError,
    CallCache,
    CommandClass,
    InvalidShareError,
    InvalidStreakError,
    JudgeModelSettings,
    JudgeRejectedError,
    JudgeTransientError,
    JudgeUnavailableError,
    LabelingSettings,
    VllmJudgeBackend,
)
from banhammer.stages import messages_commands
from judge_double import FakeJudgeBackend, answers_command_only_for, command_verdict

REPO_ROOT = Path(__file__).resolve().parents[2]
TEXTS = ["!play one", "hello there", "?why though", "/ban a", "!play one", "ordinary talk"]
KEY = "k" * 40  # pragma: allowlist secret


def params_document() -> dict[str, Any]:
    document: dict[str, Any] = yaml.safe_load(
        (REPO_ROOT / PARAMS_FILE_NAME).read_text(encoding="utf-8")
    )
    return document


def write_params(directory: Path, **labeling: object) -> None:
    document = params_document()
    document["messages"]["output_dir"] = "pool"
    document["labeling"] |= {"cache_dir": "cache", "output_dir": "flags", "sample_size": 4}
    document["labeling"] |= labeling
    (directory / PARAMS_FILE_NAME).write_text(yaml.safe_dump(document), encoding="utf-8")


@pytest.fixture
def workspace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    write_params(tmp_path)
    (tmp_path / "pool").mkdir()
    pl.DataFrame(
        {
            "message_id": [f"discord:{i}" for i in range(len(TEXTS))],
            "text": TEXTS,
            "language": ["en"] * len(TEXTS),
        }
    ).write_parquet(tmp_path / "pool" / "messages.parquet")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(API_KEY_VARIABLE, KEY)
    return tmp_path


def use_backend(monkeypatch: pytest.MonkeyPatch, backend: FakeJudgeBackend) -> list[str | None]:
    keys: list[str | None] = []

    def build(
        settings: LabelingSettings, api_key: str | None, model: JudgeModelSettings
    ) -> FakeJudgeBackend:
        keys.append(api_key)
        return backend

    monkeypatch.setattr(messages_commands, "VllmJudgeBackend", build)
    return keys


def test_a_run_writes_flags_manifest_sample_and_cache(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    backend = FakeJudgeBackend(answers_command_only_for("!play one", "/ban a"))
    keys = use_backend(monkeypatch, backend)
    messages_commands.main()
    assert keys == [KEY]
    assert backend.closed
    flags = pl.read_parquet(workspace / "flags" / "command_flags.parquet")
    assert flags["is_candidate"].to_list() == [True, False, True, True, True, False]
    only, none = "command_only", "not_command"
    assert flags["command_class"].to_list() == [only, none, none, only, only, none]
    assert flags["answer_source"].to_list() == ["judge", "rule", "judge", "judge", "cache", "rule"]
    manifest = json.loads((workspace / "flags" / "command_manifest.json").read_text("utf-8"))
    assert (manifest["messages"], manifest["candidates"]) == (6, 4)
    assert (manifest["candidates_command_only"], manifest["candidates_not_command"]) == (3, 1)
    assert manifest["candidates_command_with_content"] == 0
    assert manifest["prompt_version"] == "command-v3"
    assert (manifest["cache_calls_total"], manifest["calls_this_run"]) == (3.0, 3.0)
    sample = (workspace / "flags" / "command_sample.jsonl").read_text("utf-8").splitlines()
    assert {json.loads(line)["text"] for line in sample} <= set(TEXTS)
    assert len(CallCache(workspace / "cache" / "command_calls.jsonl")) == 3
    assert not [text for text in TEXTS if text in caplog.text]


def test_a_warm_cache_needs_neither_the_judge_nor_the_key(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_backend(monkeypatch, FakeJudgeBackend(answers_command_only_for("!play one")))
    messages_commands.main()
    monkeypatch.delenv(API_KEY_VARIABLE)

    def build(
        settings: LabelingSettings, api_key: str | None, model: JudgeModelSettings
    ) -> VllmJudgeBackend:
        def unreachable(_request: httpx2.Request) -> httpx2.Response:
            raise AssertionError

        return VllmJudgeBackend(settings, api_key, model, httpx2.MockTransport(unreachable))

    monkeypatch.setattr(messages_commands, "VllmJudgeBackend", build)
    messages_commands.main()
    again = pl.read_parquet(workspace / "flags" / "command_flags.parquet")
    assert again.height == len(TEXTS)
    assert set(again["answer_source"]) == {"cache", "rule"}


def test_an_unreachable_judge_stops_the_run_with_how_to_start_it(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(_request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused")

    def build(
        settings: LabelingSettings, api_key: str | None, model: JudgeModelSettings
    ) -> VllmJudgeBackend:
        return VllmJudgeBackend(settings, api_key, model, httpx2.MockTransport(refuse))

    monkeypatch.setattr(messages_commands, "VllmJudgeBackend", build)
    with pytest.raises(JudgeUnavailableError, match="docker compose --profile judge up"):
        messages_commands.main()
    assert not (workspace / "flags").exists()
    assert (workspace / "cache" / "command_calls.jsonl").read_text("utf-8") == ""


def test_a_missing_key_stops_a_run_that_needs_the_judge(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(API_KEY_VARIABLE)
    with pytest.raises(JudgeUnavailableError, match=API_KEY_VARIABLE):
        messages_commands.main()


def test_the_budget_stop_keeps_the_calls_and_a_rerun_finishes(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_params(workspace, max_calls=2)
    use_backend(
        monkeypatch, FakeJudgeBackend(lambda _r: command_verdict(CommandClass.COMMAND_ONLY))
    )
    with pytest.raises(BudgetExceededError):
        messages_commands.main()
    assert len(CallCache(workspace / "cache" / "command_calls.jsonl")) == 2
    assert not (workspace / "flags").exists()
    write_params(workspace, max_calls=10)
    backend = FakeJudgeBackend(lambda _r: command_verdict(CommandClass.COMMAND_ONLY))
    use_backend(monkeypatch, backend)
    messages_commands.main()
    assert len(backend.requests) == 1
    assert (workspace / "flags" / "command_flags.parquet").is_file()


def test_an_invalid_params_file_stops_before_any_call(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_params(workspace, judge_url="http://judge.example.com:8000")
    backend = FakeJudgeBackend(lambda _r: command_verdict(CommandClass.COMMAND_ONLY))
    use_backend(monkeypatch, backend)
    with pytest.raises(SettingsError, match="judge_url"):
        messages_commands.main()
    assert backend.requests == []


def test_a_judge_that_fails_every_call_stops_after_the_streak_limit(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_params(workspace, retry_delay=0, max_consecutive_invalid=2, max_invalid_share=1.0)

    def broken(_request: object) -> str:
        raise JudgeTransientError("503")

    backend = FakeJudgeBackend(broken)
    use_backend(monkeypatch, backend)
    with pytest.raises(InvalidStreakError):
        messages_commands.main()
    assert len(backend.requests) == 2 * 3
    assert not (workspace / "flags").exists()


def test_a_share_limit_of_zero_stops_the_stage_on_one_refusal_and_writes_nothing(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_params(workspace, max_invalid_share=0.0)

    def refuse_once(request: Any) -> str:
        if "!play one" in request.user:
            raise JudgeRejectedError("judge refused the input with status 400")
        return command_verdict(CommandClass.COMMAND_ONLY)

    use_backend(monkeypatch, FakeJudgeBackend(refuse_once))
    with pytest.raises(InvalidShareError, match="1 of 4 candidates"):
        messages_commands.main()
    assert not (workspace / "flags").exists()


def test_the_cache_is_closed_when_the_stage_ends(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed: list[bool] = []
    original = CallCache.close

    def record(self: CallCache) -> None:
        closed.append(True)
        original(self)

    monkeypatch.setattr(CallCache, "close", record)
    use_backend(monkeypatch, FakeJudgeBackend(answers_command_only_for()))
    messages_commands.main()
    assert closed == [True]
