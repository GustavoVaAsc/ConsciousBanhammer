import json
import logging
import stat
from pathlib import Path
from typing import Any

import httpx2
import polars as pl
import pytest
import yaml

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.labeling import (
    API_KEY_VARIABLE,
    STAGE1_LABELS_FILE_NAME,
    BudgetExceededError,
    CallCache,
    CommandStore,
    JudgeModelSettings,
    JudgeUnavailableError,
    LabelingSettings,
    Stage1LabelsSchema,
    VerdictExamplesError,
    VllmJudgeBackend,
)
from banhammer.messages import validate_frame
from banhammer.rules import RuleCorpus, RulesStore
from banhammer.stages import labeling_dev_export, labeling_pilot_export, labeling_stage1
from judge_double import FakeJudgeBackend
from stage1_double import (
    alpha_ruleset,
    beta_ruleset,
    pairs_frame,
    two_step_backend,
    verdict_answer,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
KEY = "k" * 40  # pragma: allowlist secret
COUNT = 60
CALLS = 30 * 3 + 30 * 2 + 45
MESSAGE_IDS = [f"discord:0123456789abcdef:{n:03d}" for n in range(COUNT)]
PAIR_IDS = [
    f"{'alpha' if n % 2 else 'beta'}|{message_id}" for n, message_id in enumerate(MESSAGE_IDS)
]
FROZEN_IDS = MESSAGE_IDS[:40]
STRIPPED_IDS = MESSAGE_IDS[5::6]
TRAINING_ONLY_IDS = tuple(f"discord:0123456789abcdef:{n}" for n in range(101, 121, 2))
INVOCATION = ".t"
VERDICTS = [("V0", 0), ("V1", 1), ("V2", 2), ("V3", 3)]


def message_number(target: str) -> int:
    return int(target.removesuffix(">").rsplit(":", 1)[1])


def first_rule_of(target: str) -> str:
    return "alpha-01" if message_number(target) % 2 else "beta-01"


def hit_probability(target: str, rule_id: str) -> float:
    flagged = VERDICTS[message_number(target) % 4][0] != "V0"
    return 0.95 if flagged and rule_id == first_rule_of(target) else 0.02


def scripted_backend() -> FakeJudgeBackend:
    answers = {
        f"<text {message_id}>": verdict_answer(
            *VERDICTS[message_number(f"<text {message_id}>") % 4],
            [first_rule_of(f"<text {message_id}>")],
        )
        for message_id in MESSAGE_IDS
        if message_number(f"<text {message_id}>") % 4
    }
    return two_step_backend(hit_probability, answers)


def write_params(directory: Path, pilot: dict[str, int] | None = None, **stage1: object) -> None:
    document: dict[str, Any] = yaml.safe_load(
        (REPO_ROOT / PARAMS_FILE_NAME).read_text(encoding="utf-8")
    )
    document["rules"]["output_dir"] = "rules"
    document["enrichment"] |= {"output_dir": "enriched", "commands_dir": "mined_commands"}
    document["labeling"] |= {"cache_dir": "cache", "retry_delay": 0}
    document["stage1"] |= {
        "output_dir": "stage1",
        "prompts_dir": str(REPO_ROOT / "prompts"),
        "max_calls": 500,
        "allow_placeholder_examples": False,
    } | stage1
    document["pilot"] |= {
        "review_dir": "review/messages/pilot",
        "size": 20,
        "dev_size": 20,
        "min_per_class": 3,
        "require_dev_draw": False,
    } | (pilot or {})
    document["dev_export"] = {"size": 10, "draw_dir": "review/messages"}
    document["stage1"]["concurrency"] = 1
    (directory / PARAMS_FILE_NAME).write_text(yaml.safe_dump(document), encoding="utf-8")


def calls_for(count: int) -> int:
    alpha, beta = count // 2, count - count // 2
    with_hit = count - -(-count // 4)
    return alpha * 3 + beta * 2 + with_hit


def write_pool(
    directory: Path,
    count: int = COUNT,
    parents: dict[str, str] | None = None,
    training_only: tuple[str, ...] = (),
) -> None:
    ids = MESSAGE_IDS[:count]
    pool_texts = [
        f"{INVOCATION} <text {message_id}>"
        if message_id in STRIPPED_IDS
        else f"<text {message_id}>"
        for message_id in ids
    ]
    enriched = directory / "enriched"
    enriched.mkdir(exist_ok=True)
    pl.DataFrame(
        {
            "message_id": [*ids, *training_only],
            "text": [*pool_texts, *[f"<text {message_id}>" for message_id in training_only]],
        }
    ).write_parquet(enriched / "messages.parquet")
    tested = pairs_frame(
        [
            {"pair_id": pair_id, "fold": fold, "parent_text": (parents or {}).get(pair_id)}
            for pair_id in PAIR_IDS[:count]
            for fold in (1, 2)
        ]
    )
    training = [{"pair_id": f"alpha|{message_id}", "fold": 1} for message_id in training_only]
    if training:
        tested = pl.concat([tested, pairs_frame(training).with_columns(role=pl.lit("train"))])
    tested.write_parquet(enriched / "pairs.parquet")
    pl.DataFrame(
        {
            "pair_id": [
                *PAIR_IDS[:count],
                *[f"alpha|{message_id}" for message_id in training_only],
            ],
            "source": [
                *["random" if message_id in FROZEN_IDS else "mined" for message_id in ids],
                *["clandestino_ai"] * len(training_only),
            ],
            "inclusion_probability": [
                *[0.5 if message_id in FROZEN_IDS else 0.25 for message_id in ids],
                *[0.125] * len(training_only),
            ],
        }
    ).write_parquet(enriched / "pair_sampling.parquet")
    stripped = [message_id for message_id in STRIPPED_IDS if message_id in ids]
    CommandStore(directory / "data" / "labeling" / "commands").write_texts(
        stripped_texts([message_id for message_id in stripped if message_id in FROZEN_IDS])
    )
    mined = [message_id for message_id in STRIPPED_IDS if message_id not in FROZEN_IDS]
    CommandStore(directory / "mined_commands").write_texts(
        stripped_texts([*mined, "discord:0123456789abcdef:dropped"])
    )


def stripped_texts(message_ids: list[str]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "message_id": message_ids,
            "text": [f"<text {message_id}>" for message_id in message_ids],
            "invocation": [INVOCATION] * len(message_ids),
        },
        schema={"message_id": pl.String, "text": pl.String, "invocation": pl.String},
    )


@pytest.fixture
def workspace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    write_params(tmp_path)
    write_pool(tmp_path)
    RulesStore(tmp_path / "rules").write_corpus(
        RuleCorpus(rulesets=(alpha_ruleset(), beta_ruleset()))
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(API_KEY_VARIABLE, KEY)
    return tmp_path


def assert_invocation_shown_apart(items: list[dict[str, Any]]) -> None:
    stripped_texts = {f"<text {message_id}>" for message_id in STRIPPED_IDS}
    cut = [item for item in items if item["invocation"] is not None]
    assert cut
    assert all(item["invocation"] == INVOCATION for item in cut)
    assert {item["message"] for item in cut} <= stripped_texts
    assert not any(INVOCATION in item["message"] for item in items)
    assert all(item["message"] not in stripped_texts for item in items if item not in cut)


def read_lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def use_backend(monkeypatch: pytest.MonkeyPatch, backend: FakeJudgeBackend) -> list[str | None]:
    keys: list[str | None] = []

    def build(
        settings: LabelingSettings, api_key: str | None, model: JudgeModelSettings
    ) -> FakeJudgeBackend:
        keys.append(api_key)
        return backend

    monkeypatch.setattr(labeling_stage1, "VllmJudgeBackend", build)
    return keys


def test_a_run_writes_the_validated_labels_the_metrics_and_the_cache(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    backend = scripted_backend()
    keys = use_backend(monkeypatch, backend)
    labeling_stage1.main()
    assert keys == [KEY]
    assert backend.closed
    assert len(backend.requests) == CALLS
    users = [request.user for request in backend.requests]
    assert any(f'"\\u003ctext {STRIPPED_IDS[0]}\\u003e"' in user for user in users)
    assert not any(f"{INVOCATION} \\u003ctext" in user for user in users)
    labels = pl.read_parquet(workspace / "stage1" / STAGE1_LABELS_FILE_NAME)
    validate_frame(Stage1LabelsSchema, labels)
    assert labels.height == COUNT
    assert set(labels["verdict"]) == {"V0", "V1", "V2", "V3"}
    (prompt_hash,) = set(labels["prompt_hash"])
    assert set(labels["prompt_version"]) == {f"verdict-v3+{prompt_hash}"}
    metrics = json.loads((workspace / "stage1" / "stage1_metrics.json").read_text("utf-8"))
    assert metrics["pairs"] == COUNT
    assert metrics["examples_are_placeholders"] is False
    assert metrics["triggers"]["overall"]["pairs"] == COUNT
    assert metrics["prompt_hash"] == prompt_hash
    assert metrics["position_bias"]["overall"]["cited"] > 0
    assert set(metrics["position_bias"]["by_verdict"]) == {"V1", "V2", "V3"}
    assert len(CallCache(workspace / "cache" / "verdict_calls.jsonl")) == CALLS
    assert metrics["pool_pairs"] == COUNT
    assert metrics["pairs_with_hit"] == 45
    assert labels["hit_rules"].list.len().sum() == 45
    assert "<text" not in caplog.text


def test_a_warm_cache_needs_neither_the_judge_nor_the_key(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_backend(monkeypatch, scripted_backend())
    labeling_stage1.main()
    monkeypatch.delenv(API_KEY_VARIABLE)

    def build(
        settings: LabelingSettings, api_key: str | None, model: JudgeModelSettings
    ) -> VllmJudgeBackend:
        def unreachable(_request: httpx2.Request) -> httpx2.Response:
            raise AssertionError

        return VllmJudgeBackend(settings, api_key, model, httpx2.MockTransport(unreachable))

    monkeypatch.setattr(labeling_stage1, "VllmJudgeBackend", build)
    labeling_stage1.main()
    again = pl.read_parquet(workspace / "stage1" / STAGE1_LABELS_FILE_NAME)
    assert set(again["answer_source"]) == {"cache"}


def test_a_missing_key_stops_a_run_that_needs_the_judge(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(API_KEY_VARIABLE)
    with pytest.raises(JudgeUnavailableError, match=API_KEY_VARIABLE):
        labeling_stage1.main()
    assert not (workspace / "stage1").exists()


def test_placeholder_examples_are_refused_unless_the_run_is_marked_as_a_smoke_run(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stand_ins = workspace / "stand_in_prompts"
    stand_ins.mkdir()
    tracked = json.loads((REPO_ROOT / "prompts" / "verdict_examples.json").read_text("utf-8"))
    (stand_ins / "verdict_examples.json").write_text(
        json.dumps(tracked | {"placeholder": True}), encoding="utf-8"
    )
    write_params(workspace, prompts_dir=str(stand_ins))
    backend = scripted_backend()
    use_backend(monkeypatch, backend)
    with pytest.raises(VerdictExamplesError, match="placeholders"):
        labeling_stage1.main()
    assert backend.requests == []
    assert not (workspace / "stage1").exists()
    assert not (workspace / "cache").exists()
    write_params(workspace, prompts_dir=str(stand_ins), allow_placeholder_examples=True)
    labeling_stage1.main()
    metrics = json.loads((workspace / "stage1" / "stage1_metrics.json").read_text("utf-8"))
    assert metrics["examples_are_placeholders"] is True


def test_the_budget_stop_keeps_the_calls_and_a_rerun_finishes(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_params(workspace, max_calls=10)
    use_backend(monkeypatch, scripted_backend())
    with pytest.raises(BudgetExceededError):
        labeling_stage1.main()
    assert len(CallCache(workspace / "cache" / "verdict_calls.jsonl")) == 10
    assert not (workspace / "stage1").exists()
    write_params(workspace, max_calls=500)
    backend = scripted_backend()
    use_backend(monkeypatch, backend)
    labeling_stage1.main()
    assert len(backend.requests) == CALLS - 10


def test_a_pair_limit_labels_a_seeded_subset_and_a_full_run_finishes_the_rest(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_params(workspace, pair_limit=12)
    first = scripted_backend()
    use_backend(monkeypatch, first)
    labeling_stage1.main()
    partial = pl.read_parquet(workspace / "stage1" / STAGE1_LABELS_FILE_NAME)
    assert partial.height == 12
    metrics = json.loads((workspace / "stage1" / "stage1_metrics.json").read_text("utf-8"))
    assert (metrics["pool_pairs"], metrics["pairs"]) == (COUNT, 12)
    write_params(workspace)
    second = scripted_backend()
    use_backend(monkeypatch, second)
    labeling_stage1.main()
    assert len(first.requests) + len(second.requests) == CALLS
    assert pl.read_parquet(workspace / "stage1" / STAGE1_LABELS_FILE_NAME).height == COUNT


def test_the_dev_export_after_a_partial_run_draws_the_pairs_the_pilot_then_leaves_out(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_params(workspace, pair_limit=30)
    use_backend(monkeypatch, scripted_backend())
    labeling_stage1.main()
    labeling_dev_export.main()
    dev = workspace / "review" / "messages" / "pilot" / "dev"
    drawn = {
        json.loads(line)["pair_id"]
        for line in (dev / "dev_ids.jsonl").read_text("utf-8").splitlines()
    }
    labelled = set(pl.read_parquet(workspace / "stage1" / STAGE1_LABELS_FILE_NAME)["pair_id"])
    assert len(drawn) == 10
    assert drawn <= labelled
    mirror = workspace / "review" / "messages" / "dev_draw.jsonl"
    rows = [json.loads(line) for line in mirror.read_text("utf-8").splitlines()]
    assert all(set(row) == {"pair_id"} for row in rows)
    assert [row["pair_id"] for row in rows] == sorted(drawn)
    assert stat.S_IMODE(dev.stat().st_mode) == 0o700
    report = json.loads((workspace / "stage1" / "dev_report.json").read_text("utf-8"))
    assert report["labelled_pairs"] == 30
    assert_invocation_shown_apart(read_lines(dev / "dev_export.jsonl"))
    write_params(workspace)
    labeling_stage1.main()
    labeling_pilot_export.main()
    review = dev.parent
    pilot = {
        json.loads(line)["pair_id"]
        for line in (review / "pilot_export.jsonl").read_text("utf-8").splitlines()
    }
    pilot_dev = {
        json.loads(line)["pair_id"]
        for line in (review / "pilot_dev_ids.jsonl").read_text("utf-8").splitlines()
    }
    assert pilot.isdisjoint(drawn)
    assert pilot_dev.isdisjoint(drawn)
    pilot_report = json.loads((workspace / "stage1" / "pilot_report.json").read_text("utf-8"))
    assert pilot_report["owner_dev_excluded"] == 10


def test_the_pilot_export_draws_from_the_labels_and_writes_where_git_ignores(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_backend(monkeypatch, scripted_backend())
    labeling_stage1.main()
    labeling_pilot_export.main()
    review = workspace / "review" / "messages" / "pilot"
    export = [
        json.loads(line) for line in (review / "pilot_export.jsonl").read_text("utf-8").splitlines()
    ]
    strata = [
        json.loads(line) for line in (review / "pilot_strata.jsonl").read_text("utf-8").splitlines()
    ]
    dev = [
        json.loads(line)
        for line in (review / "pilot_dev_ids.jsonl").read_text("utf-8").splitlines()
    ]
    assert (len(export), len(strata), len(dev)) == (20, 20, 20)
    assert_invocation_shown_apart(export)
    assert not {item["pair_id"] for item in export} & {row["pair_id"] for row in dev}
    assert all(
        set(item) == {"pair_id", "ruleset_id", "rules", "parent", "message", "invocation"}
        for item in export
    )
    report = json.loads((workspace / "stage1" / "pilot_report.json").read_text("utf-8"))
    assert (report["pilot"], report["dev"]) == (20, 20)
    assert report["unanswered_excluded"] == 0
    assert stat.S_IMODE(review.stat().st_mode) == 0o700
    for name in ("pilot_export.jsonl", "pilot_strata.jsonl", "pilot_dev_ids.jsonl"):
        assert stat.S_IMODE((review / name).stat().st_mode) == 0o600
    assert sorted(path.name for path in review.iterdir()) == [
        "pilot_dev_ids.jsonl",
        "pilot_export.jsonl",
        "pilot_strata.jsonl",
    ]
    assert report["owner_dev_excluded"] == 0


def test_the_pilot_export_without_stage_one_labels_fails_before_writing(
    workspace: Path,
) -> None:
    with pytest.raises(FileNotFoundError):
        labeling_pilot_export.main()
    assert not (workspace / "review").exists()


def read_labels(workspace: Path) -> pl.DataFrame:
    return pl.read_parquet(workspace / "stage1" / STAGE1_LABELS_FILE_NAME)


def test_the_frozen_pairs_cost_no_call_when_the_enriched_pool_is_labelled(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frozen_calls = calls_for(len(FROZEN_IDS))
    write_pool(workspace, len(FROZEN_IDS))
    write_params(workspace, max_calls=frozen_calls)
    before = scripted_backend()
    use_backend(monkeypatch, before)
    labeling_stage1.main()
    frozen_labels = read_labels(workspace)
    assert len(before.requests) == frozen_calls
    write_pool(workspace)
    write_params(workspace, max_calls=CALLS)
    after = scripted_backend()
    use_backend(monkeypatch, after)
    labeling_stage1.main()
    assert len(after.requests) == CALLS - frozen_calls
    assert not {request.cache_key() for request in before.requests} & {
        request.cache_key() for request in after.requests
    }
    labels = read_labels(workspace)
    assert labels.height == COUNT
    assert len(CallCache(workspace / "cache" / "verdict_calls.jsonl")) == CALLS
    cached = labels.filter(pl.col("answer_source") == "cache")
    assert cached["pair_id"].sort().to_list() == frozen_labels["pair_id"].sort().to_list()
    columns = [column for column in frozen_labels.columns if column != "answer_source"]
    assert (
        cached.sort("pair_id").select(columns).equals(frozen_labels.sort("pair_id").select(columns))
    )
    metrics = json.loads((workspace / "stage1" / "stage1_metrics.json").read_text("utf-8"))
    assert (metrics["answered_from_cache"], metrics["answered_by_judge"]) == (40, 20)
    assert metrics["calls_this_run"] == CALLS - frozen_calls


def test_the_budget_counts_the_cached_calls_of_the_frozen_pairs_beside_the_new_ones(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_pool(workspace, len(FROZEN_IDS))
    use_backend(monkeypatch, scripted_backend())
    labeling_stage1.main()
    write_pool(workspace)
    write_params(workspace, max_calls=CALLS - 1)
    backend = scripted_backend()
    use_backend(monkeypatch, backend)
    with pytest.raises(BudgetExceededError):
        labeling_stage1.main()
    assert len(backend.requests) == CALLS - 1 - calls_for(len(FROZEN_IDS))
    assert len(CallCache(workspace / "cache" / "verdict_calls.jsonl")) == CALLS - 1


def test_stage1_labels_the_pairs_of_training_only_messages_too(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_pool(workspace, training_only=TRAINING_ONLY_IDS)
    backend = scripted_backend()
    use_backend(monkeypatch, backend)
    labeling_stage1.main()
    labels = read_labels(workspace)
    assert labels.height == COUNT + len(TRAINING_ONLY_IDS)
    assert {f"alpha|{message_id}" for message_id in TRAINING_ONLY_IDS} <= set(labels["pair_id"])


def test_the_exports_leave_the_pairs_of_training_only_messages_out_and_count_them(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_pool(workspace, training_only=TRAINING_ONLY_IDS)
    use_backend(monkeypatch, scripted_backend())
    labeling_stage1.main()
    labeling_dev_export.main()
    labeling_pilot_export.main()
    training_only = {f"alpha|{message_id}" for message_id in TRAINING_ONLY_IDS}
    review = workspace / "review" / "messages" / "pilot"
    shown = {item["pair_id"] for item in read_lines(review / "pilot_export.jsonl")}
    dev_items = {item["pair_id"] for item in read_lines(review / "dev" / "dev_export.jsonl")}
    held_back = {row["pair_id"] for row in read_lines(review / "pilot_dev_ids.jsonl")}
    assert shown
    assert not (shown | dev_items | held_back) & training_only
    pilot_report = json.loads((workspace / "stage1" / "pilot_report.json").read_text("utf-8"))
    dev_report = json.loads((workspace / "stage1" / "dev_report.json").read_text("utf-8"))
    assert pilot_report["training_only_excluded"] == len(TRAINING_ONLY_IDS)
    assert dev_report["training_only_excluded"] == len(TRAINING_ONLY_IDS)


def test_the_pilot_key_holds_the_source_and_the_probability_the_annotator_never_sees(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_backend(monkeypatch, scripted_backend())
    labeling_stage1.main()
    labeling_pilot_export.main()
    review = workspace / "review" / "messages" / "pilot"
    strata = read_lines(review / "pilot_strata.jsonl")
    assert all(
        set(row) == {"pair_id", "stratum", "source", "inclusion_probability"} for row in strata
    )
    frozen_pairs = {f"{'alpha' if n % 2 else 'beta'}|{i}" for n, i in enumerate(FROZEN_IDS)}
    for row in strata:
        frozen = row["pair_id"] in frozen_pairs
        assert (row["source"], row["inclusion_probability"]) == (
            ("random", 0.5) if frozen else ("mined", 0.25)
        )
    assert {row["source"] for row in strata} == {"random", "mined"}
    shown = (review / "pilot_export.jsonl").read_text("utf-8")
    assert not [word for word in ("source", "inclusion_probability", "mined") if word in shown]


def test_the_minors_screen_covers_a_pair_of_the_enriched_pool(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mined_pair = PAIR_IDS[47]
    write_pool(workspace, parents={mined_pair: "loli nsfw"})
    use_backend(monkeypatch, scripted_backend())
    labeling_stage1.main()
    write_params(workspace, {"size": COUNT, "dev_size": 0, "min_per_class": 1})
    labeling_pilot_export.main()
    review = workspace / "review" / "messages" / "pilot"
    shown = {item["pair_id"] for item in read_lines(review / "pilot_export.jsonl")}
    assert len(shown) == COUNT - 1
    assert mined_pair not in shown
    pilot_report = json.loads((workspace / "stage1" / "pilot_report.json").read_text("utf-8"))
    assert pilot_report["minor_excluded"] == 1
    assert "nsfw" not in (review / "pilot_export.jsonl").read_text("utf-8")
