from pathlib import Path
from typing import Any

import polars as pl
import pytest
import yaml

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.pairing import (
    INVARIANTS_REPORT_FILE_NAME,
    PAIRING_SECTION,
    SPLIT_INVARIANT_SUITE,
    Invariant,
    InvariantReport,
    PairingStore,
    SplitInvariantError,
)
from banhammer.stages import pairs_build, split_invariants
from pairing_scenario import RULESETS, write_messages, write_rules

REPO_ROOT = Path(__file__).resolve().parents[2]
MESSAGES_PER_RULESET = 10


@pytest.fixture
def workspace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    document: dict[str, Any] = yaml.safe_load(
        (REPO_ROOT / PARAMS_FILE_NAME).read_text(encoding="utf-8")
    )
    document["messages"]["output_dir"] = "messages"
    document["rules"]["output_dir"] = "rules"
    document[PAIRING_SECTION] |= {
        "output_dir": "pairs",
        "n_folds": 2,
        "messages_per_ruleset": MESSAGES_PER_RULESET,
    }
    (tmp_path / PARAMS_FILE_NAME).write_text(yaml.safe_dump(document), encoding="utf-8")
    write_messages(tmp_path / "messages")
    write_rules(tmp_path / "rules")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        split_invariants, "SPLIT_INVARIANT_SUITE", str(REPO_ROOT / SPLIT_INVARIANT_SUITE)
    )
    return tmp_path


def test_pairs_build_writes_the_pairs_and_the_invariants_hold(workspace: Path) -> None:
    pairs_build.main()
    assert (
        PairingStore(workspace / "pairs").read_pairs().height
        == len(RULESETS) * MESSAGES_PER_RULESET
    )
    split_invariants.main()
    report = InvariantReport.model_validate_json(
        (workspace / "pairs" / INVARIANTS_REPORT_FILE_NAME).read_text(encoding="utf-8")
    )
    assert len(report.passed) == len(Invariant) + 1
    assert all(
        any(f"[{invariant.value}]" in name for name in report.passed) for invariant in Invariant
    )


def test_a_leak_between_partitions_fails_the_invariant_stage(workspace: Path) -> None:
    pairs_build.main()
    path = workspace / "pairs" / "message_partitions.parquet"
    messages = pl.read_parquet(path)
    leaked = messages.with_columns(channel_id=pl.lit("one-channel-for-all"))
    leaked.write_parquet(path)
    with pytest.raises(SplitInvariantError):
        split_invariants.main()
    assert not (workspace / "pairs" / INVARIANTS_REPORT_FILE_NAME).exists()


def test_the_stages_read_only_the_sections_they_declare() -> None:
    assert pairs_build.Params.read_keys() >= {"core.seed", "pairing.n_folds", "rules.output_dir"}
    assert split_invariants.Params.read_keys() == {
        "messages.output_dir",
        "pairing.fold_size_tolerance",
        "pairing.holdout.en",
        "pairing.holdout.es",
        "pairing.holdout_share_tolerance",
        "pairing.messages_per_ruleset",
        "pairing.n_folds",
        "pairing.output_dir",
        "rules.output_dir",
    }
