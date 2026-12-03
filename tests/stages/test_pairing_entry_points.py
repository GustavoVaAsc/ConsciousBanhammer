from pathlib import Path
from typing import Any

import polars as pl
import pytest
import yaml

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.labeling import CommandClass, CommandStore
from banhammer.pairing import (
    INVARIANTS_REPORT_FILE_NAME,
    PAIRING_SECTION,
    SPLIT_INVARIANT_SUITE,
    ExclusionCoverageError,
    Invariant,
    InvariantReport,
    PairingStore,
    SplitInvariantError,
)
from banhammer.stages import pairs_build, split_invariants
from pairing_scenario import FOLDS, RULESETS, write_messages, write_rules

REPO_ROOT = Path(__file__).resolve().parents[2]
MESSAGES_PER_RULESET = 12
COMMAND_ONLY_INDEXES = (1, 4)


def write_flags(directory: Path) -> None:
    ids = pl.read_parquet(directory.parent / "messages" / "messages.parquet")["message_id"]
    classes = [
        CommandClass.COMMAND_ONLY
        if int(message_id.rsplit("-", 1)[1]) in COMMAND_ONLY_INDEXES
        else None
        if message_id.endswith("-2")
        else CommandClass.NOT_COMMAND
        for message_id in ids
    ]
    CommandStore(directory).write_flags(
        pl.DataFrame(
            {
                "message_id": ids,
                "is_candidate": [True] * ids.len(),
                "command_class": [None if value is None else value.value for value in classes],
                "answer_source": ["judge"] * ids.len(),
            }
        )
    )


@pytest.fixture
def workspace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    document: dict[str, Any] = yaml.safe_load(
        (REPO_ROOT / PARAMS_FILE_NAME).read_text(encoding="utf-8")
    )
    document["messages"]["output_dir"] = "messages"
    document["rules"]["output_dir"] = "rules"
    document["labeling"]["output_dir"] = "flags"
    document[PAIRING_SECTION] |= {
        "output_dir": "pairs",
        "outer_folds": FOLDS,
        "messages_per_ruleset": MESSAGES_PER_RULESET,
        "heldout_messages_per_ruleset": MESSAGES_PER_RULESET // FOLDS,
    }
    (tmp_path / PARAMS_FILE_NAME).write_text(yaml.safe_dump(document), encoding="utf-8")
    write_messages(tmp_path / "messages")
    write_rules(tmp_path / "rules")
    write_flags(tmp_path / "flags")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        split_invariants, "SPLIT_INVARIANT_SUITE", str(REPO_ROOT / SPLIT_INVARIANT_SUITE)
    )
    return tmp_path


def test_pairs_build_writes_the_pairs_and_the_invariants_hold(workspace: Path) -> None:
    pairs_build.main()
    pairs = PairingStore(workspace / "pairs").read_pairs()
    assert pairs.filter(pl.col("role") == "test").height == len(RULESETS) * MESSAGES_PER_RULESET
    assert pairs.filter(pl.col("role") == "train").height > 0
    split_invariants.main()
    report = InvariantReport.model_validate_json(
        (workspace / "pairs" / INVARIANTS_REPORT_FILE_NAME).read_text(encoding="utf-8")
    )
    assert len(report.passed) == len(Invariant) + 1
    assert all(
        any(f"[{invariant.value}]" in name for name in report.passed) for invariant in Invariant
    )


def test_a_command_only_message_is_never_paired_and_an_unknown_one_is_kept(
    workspace: Path,
) -> None:
    pairs_build.main()
    flags = CommandStore(workspace / "flags").read_flags()
    command_only = set(flags.filter(pl.col("command_class") == "command_only")["message_id"])
    unknown = set(flags.filter(pl.col("command_class").is_null())["message_id"])
    paired = set(PairingStore(workspace / "pairs").read_pairs()["message_id"])
    assert command_only
    assert not paired & command_only
    assert paired & unknown
    counts = PairingStore(workspace / "pairs").read_manifest().counts
    assert counts.left_out_command_only == {"en": 48, "es": 48}


def test_flags_that_miss_a_pool_message_stop_the_build(workspace: Path) -> None:
    store = CommandStore(workspace / "flags")
    store.write_flags(store.read_flags().head(10))
    with pytest.raises(ExclusionCoverageError):
        pairs_build.main()
    assert not (workspace / "pairs").exists()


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
    assert pairs_build.Params.read_keys() >= {
        "core.seed",
        "pairing.outer_folds",
        "rules.output_dir",
    }
    assert split_invariants.Params.read_keys() == {
        "labeling.output_dir",
        "messages.output_dir",
        "pairing.fold_language_share_tolerance",
        "pairing.fold_size_tolerance",
        "pairing.heldout_messages_per_ruleset",
        "pairing.messages_per_ruleset",
        "pairing.outer_folds",
        "pairing.output_dir",
        "rules.output_dir",
    }
