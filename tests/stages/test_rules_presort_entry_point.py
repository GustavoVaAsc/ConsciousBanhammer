import json
from pathlib import Path
from typing import Any

import httpx2
import pytest
import yaml

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.embeddings import SentenceTransformerEmbedder
from banhammer.labeling import (
    API_KEY_VARIABLE,
    PRESORT_METRICS_FILE_NAME,
    PRESORT_QUEUE_FILE_NAME,
    RULE_PAIR_CALLS_FILE_NAME,
    BudgetExceededError,
    CallCache,
    JudgeCallSettings,
    JudgeModelSettings,
    JudgeUnavailableError,
    VllmJudgeBackend,
)
from banhammer.rules import ENTAILMENT_DECISIONS_FILE_NAME, CrossEncoderEntailmentScorer
from banhammer.stages import rules_atomize, rules_candidates, rules_presort
from embedder_double import FakeEmbedder
from entailment_double import FakeEntailmentScorer
from judge_double import FakeJudgeBackend, rule_pair_backend
from rule_stage_corpus import PROBABILITIES, VECTORS, write_rulesets

REPO_ROOT = Path(__file__).resolve().parents[2]
KEY = "k" * 40  # pragma: allowlist secret


def write_params(directory: Path, **presort: object) -> None:
    document: dict[str, Any] = yaml.safe_load(
        (REPO_ROOT / PARAMS_FILE_NAME).read_text(encoding="utf-8")
    )
    document["rules"] |= {
        "rulesets_dir": "in",
        "output_dir": "out",
        "review_dir": "review",
        "entail_high": 0.8,
        "entail_low": 0.2,
    }
    document["labeling"] |= {"cache_dir": "cache"}
    document["presort"] |= presort
    (directory / PARAMS_FILE_NAME).write_text(yaml.safe_dump(document), encoding="utf-8")


def high_for_streamers(first: str, second: str) -> float:
    return 0.8 if "streamers" in first + second else 0.1


@pytest.fixture
def workspace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    write_params(tmp_path)
    write_rulesets(tmp_path / "in")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(API_KEY_VARIABLE, KEY)
    monkeypatch.setattr(
        SentenceTransformerEmbedder, "from_hub", lambda _s, _d: FakeEmbedder(VECTORS)
    )
    monkeypatch.setattr(
        CrossEncoderEntailmentScorer,
        "from_hub",
        lambda _s, _d, _t: FakeEntailmentScorer(PROBABILITIES),
    )
    rules_atomize.main()
    rules_candidates.main()
    decision = {"rule_a": "one-1", "rule_b": "two-1", "accept": True}
    (tmp_path / "review" / ENTAILMENT_DECISIONS_FILE_NAME).write_text(
        json.dumps(decision) + "\n", encoding="utf-8"
    )
    return tmp_path


def use_backend(monkeypatch: pytest.MonkeyPatch, backend: FakeJudgeBackend) -> list[str | None]:
    keys: list[str | None] = []

    def build(
        settings: JudgeCallSettings, api_key: str | None, model: JudgeModelSettings
    ) -> FakeJudgeBackend:
        keys.append(api_key)
        return backend

    monkeypatch.setattr(rules_presort, "VllmJudgeBackend", build)
    return keys


def test_a_run_sorts_the_queue_and_writes_the_metrics_and_the_cache(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = rule_pair_backend(high_for_streamers)
    keys = use_backend(monkeypatch, backend)
    rules_presort.main()
    assert keys == [KEY]
    assert backend.closed
    queue = (workspace / "review" / PRESORT_QUEUE_FILE_NAME).read_text(encoding="utf-8")
    (line,) = [json.loads(text) for text in queue.splitlines()]
    assert (line["rule_a"], line["rule_b"]) == ("one-1", "three-1")
    assert line["p_same"] == pytest.approx(0.8)
    metrics = json.loads((workspace / "out" / PRESORT_METRICS_FILE_NAME).read_text("utf-8"))
    assert (metrics["queue_pairs"], metrics["decided_pairs"]) == (1, 1)
    assert metrics["calls_this_run"] == 4.0
    assert len(CallCache(workspace / "cache" / RULE_PAIR_CALLS_FILE_NAME)) == 4


def test_a_warm_cache_needs_neither_the_judge_nor_the_key(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_backend(monkeypatch, rule_pair_backend(high_for_streamers))
    rules_presort.main()
    monkeypatch.delenv(API_KEY_VARIABLE)

    def build(
        settings: JudgeCallSettings, api_key: str | None, model: JudgeModelSettings
    ) -> VllmJudgeBackend:
        def unreachable(_request: httpx2.Request) -> httpx2.Response:
            raise AssertionError

        return VllmJudgeBackend(settings, api_key, model, httpx2.MockTransport(unreachable))

    monkeypatch.setattr(rules_presort, "VllmJudgeBackend", build)
    rules_presort.main()
    metrics = json.loads((workspace / "out" / PRESORT_METRICS_FILE_NAME).read_text("utf-8"))
    assert metrics["calls_this_run"] == 0.0


def test_a_missing_key_stops_a_run_that_needs_the_judge(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(API_KEY_VARIABLE)
    with pytest.raises(JudgeUnavailableError, match=API_KEY_VARIABLE):
        rules_presort.main()
    assert not (workspace / "review" / PRESORT_QUEUE_FILE_NAME).exists()


def test_the_budget_of_the_presort_is_its_own_key(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_params(workspace, max_calls=2)
    use_backend(monkeypatch, rule_pair_backend(high_for_streamers))
    with pytest.raises(BudgetExceededError):
        rules_presort.main()
    assert len(CallCache(workspace / "cache" / RULE_PAIR_CALLS_FILE_NAME)) == 2
    assert not (workspace / "out" / PRESORT_METRICS_FILE_NAME).exists()
