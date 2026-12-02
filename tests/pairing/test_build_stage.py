from pathlib import Path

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
from pairing_scenario import pool_rows, write_messages, write_rules

POOL_IDS = frozenset(str(row["message_id"]) for row in pool_rows())


def stage_for(tmp_path: Path, exclusions: MessageExclusions) -> tuple[PairBuildStage, PairingStore]:
    write_messages(tmp_path / "messages")
    write_rules(tmp_path / "rules")
    settings = build_settings(n_folds=2, messages_per_ruleset=10)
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
    assert stage.run() == 60
    assert store.read_pairs().height == 60
    assert sum(store.read_manifest().counts.pairs_per_ruleset.values()) == 60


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
