from pathlib import Path

from banhammer.pairing import (
    PairBuilder,
    PairBuildStage,
    PairingSources,
    PairingStore,
)
from pairing_frames import build_settings
from pairing_scenario import write_messages, write_rules


def test_the_stage_reads_the_sources_and_writes_the_artifacts(tmp_path: Path) -> None:
    write_messages(tmp_path / "messages")
    write_rules(tmp_path / "rules")
    settings = build_settings(n_folds=2, messages_per_ruleset=10)
    store = PairingStore(tmp_path / "pairs")
    stage = PairBuildStage(
        PairingSources(tmp_path / "messages", tmp_path / "rules"),
        PairBuilder(settings, 5),
        store,
    )
    assert stage.run() == 60
    assert store.read_pairs().height == 60
    assert sum(store.read_manifest().counts.pairs_per_ruleset.values()) == 60
