from pathlib import Path

import polars as pl
import pytest

from banhammer.pairing import (
    ExclusionCoverageError,
    MessageExclusions,
    PairBuilder,
    PairBuildStage,
    PairingSources,
    PairingStore,
)
from pairing_frames import build_settings
from pairing_scenario import FOLDS, pool_rows, write_messages, write_rules

POOL_IDS = frozenset(str(row["message_id"]) for row in pool_rows())
MESSAGES_PER_RULESET = 12


def stage_for(tmp_path: Path, exclusions: MessageExclusions) -> tuple[PairBuildStage, PairingStore]:
    write_messages(tmp_path / "messages")
    write_rules(tmp_path / "rules")
    settings = build_settings(outer_folds=FOLDS, messages_per_ruleset=MESSAGES_PER_RULESET)
    store = PairingStore(tmp_path / "pairs")
    stage = PairBuildStage(
        PairingSources(tmp_path / "messages", tmp_path / "rules"),
        exclusions,
        PairBuilder(settings, 5),
        store,
    )
    return stage, store


def test_the_stage_reads_the_sources_and_writes_the_artifacts(tmp_path: Path) -> None:
    stage, store = stage_for(tmp_path, MessageExclusions(POOL_IDS, frozenset()))
    rows = stage.run()
    pairs = store.read_pairs()
    assert rows == pairs.height
    assert pairs.filter(pl.col("role") == "test").height == 6 * MESSAGES_PER_RULESET
    assert sum(store.read_manifest().counts.pairs_per_ruleset.values()) == 6 * MESSAGES_PER_RULESET


def test_the_stage_never_pairs_an_excluded_message(tmp_path: Path) -> None:
    excluded = frozenset(message_id for message_id in POOL_IDS if message_id.endswith("-0"))
    stage, store = stage_for(tmp_path, MessageExclusions(POOL_IDS, excluded))
    stage.run()
    assert not set(store.read_pairs()["message_id"]) & excluded
    assert sum(store.read_manifest().counts.left_out_command_only.values()) == len(excluded)


def test_flags_that_do_not_cover_the_pool_stop_the_stage_before_anything_is_written(
    tmp_path: Path,
) -> None:
    stage, _ = stage_for(tmp_path, MessageExclusions(frozenset(), frozenset()))
    with pytest.raises(ExclusionCoverageError):
        stage.run()
    assert not (tmp_path / "pairs").exists()
