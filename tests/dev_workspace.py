import datetime
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import yaml

from banhammer.core.constants import PARAMS_FILE_NAME, Verdict
from banhammer.core.records import HumanVerdictLabel
from banhammer.labeling import (
    API_KEY_VARIABLE,
    DEV_HUMAN_LABELS_FILE_NAME,
    STEPB_CALLS_FILE_NAME,
    CommandStore,
    DevSource,
    DevStratum,
    PilotStore,
    open_ledger,
)
from banhammer.rules import RuleCorpus, RulesStore
from stage1_double import alpha_ruleset, beta_ruleset, pairs_frame

REPO_ROOT = Path(__file__).resolve().parents[1]
KEY = "k" * 40  # pragma: allowlist secret
OWNER_VIOLATIONS = {0: False, 1: True, 2: False, 3: True, 4: False, 5: True}
MESSAGE_IDS = [f"discord:0123456789abcdef:{n:03d}" for n in range(8)]
PAIR_IDS = [f"alpha|{message_id}" for message_id in MESSAGE_IDS]
DRAWN = PAIR_IDS[:6]
RULES = 3


def message_number(target: str) -> int:
    return int(target.removesuffix(">").rsplit(":", 1)[1])


def p_yes(target: str, _rule_id: str) -> float:
    return 0.95 if message_number(target) % 2 else 0.2


def owner_label(pair_id: str, *, violation: bool, skipped: bool = False) -> HumanVerdictLabel:
    return HumanVerdictLabel(
        pair_id=pair_id,
        verdict=None if skipped else (Verdict.V1 if violation else Verdict.V0),
        severity=None if skipped else (1 if violation else 0),
        rule_ids=("alpha-01",) if violation and not skipped else (),
        discretion_used=False,
        skipped=skipped,
        labelled_at=datetime.datetime(2026, 12, 4, tzinfo=datetime.UTC),
        annotator="owner",
    )


def write_params(directory: Path, hit_variant: str = "plain") -> None:
    document: dict[str, Any] = yaml.safe_load(
        (REPO_ROOT / PARAMS_FILE_NAME).read_text(encoding="utf-8")
    )
    document["rules"]["output_dir"] = "rules"
    document["enrichment"] |= {"output_dir": "enriched", "commands_dir": "mined_commands"}
    document["labeling"] |= {"cache_dir": "cache", "retry_delay": 0}
    document["stage1"] |= {
        "output_dir": "stage1",
        "prompts_dir": str(REPO_ROOT / "prompts"),
        "concurrency": 1,
    }
    document["pilot"]["review_dir"] = "review/messages/pilot"
    document["dev_export"] = {"size": 6, "draw_dir": "review/messages"}
    document["stepb_bakeoff"] |= {"output_dir": "stepb"}
    document["openrouter"] |= {"retry_delay": 0, "start_new_ledger": False}
    document["hit_bakeoff"] |= {
        "output_dir": "bakeoff",
        "max_calls": 500,
        "hit_variant": hit_variant,
    }
    (directory / PARAMS_FILE_NAME).write_text(yaml.safe_dump(document), encoding="utf-8")


def write_labels(directory: Path, labels: list[HumanVerdictLabel]) -> None:
    path = directory / "review" / "messages" / DEV_HUMAN_LABELS_FILE_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(label.model_dump_json() + "\n" for label in labels), encoding="utf-8")


def build_workspace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    write_params(tmp_path)
    (tmp_path / "enriched").mkdir()
    pl.DataFrame(
        {"message_id": MESSAGE_IDS, "text": [f"<text {message_id}>" for message_id in MESSAGE_IDS]}
    ).write_parquet(tmp_path / "enriched" / "messages.parquet")
    no_texts = pl.DataFrame(
        schema={"message_id": pl.String, "text": pl.String, "invocation": pl.String}
    )
    CommandStore(tmp_path / "data" / "labeling" / "commands").write_texts(no_texts)
    CommandStore(tmp_path / "mined_commands").write_texts(no_texts)
    RulesStore(tmp_path / "rules").write_corpus(
        RuleCorpus(rulesets=(alpha_ruleset(), beta_ruleset()))
    )
    pairs = pairs_frame(
        [{"pair_id": pair_id, "fold": fold} for pair_id in PAIR_IDS for fold in (1, 2)]
    )
    pairs.write_parquet(tmp_path / "enriched" / "pairs.parquet")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(API_KEY_VARIABLE, KEY)
    PilotStore(Path("review/messages/pilot"), Path("stage1")).write_dev_draw(
        DevStratum(pair_id=pair_id, source=DevSource.UNIFORM if n % 2 else DevSource.HIT)
        for n, pair_id in enumerate(DRAWN)
    )
    write_labels(
        tmp_path,
        [owner_label(pair_id, violation=OWNER_VIOLATIONS[n]) for n, pair_id in enumerate(DRAWN)],
    )
    return tmp_path


def create_ledger(directory: Path) -> Path:
    """The empty dollar ledger a workspace that has spent nothing yet starts from."""
    path = directory / "cache" / STEPB_CALLS_FILE_NAME
    open_ledger(path, start_new_ledger=True).close()
    return path
