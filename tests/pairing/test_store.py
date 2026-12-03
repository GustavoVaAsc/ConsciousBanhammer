import json
from pathlib import Path

import polars as pl
import pytest

from banhammer.messages import MessageSchemaError
from banhammer.pairing import (
    ArtifactError,
    PairBuild,
    PairBuilder,
    PairingStore,
    PairsManifest,
)
from pairing_frames import build_settings
from pairing_scenario import FOLDS, exclusions_for, pairing_inputs


def small_build() -> PairBuild:
    settings = build_settings(outer_folds=FOLDS, messages_per_ruleset=6)
    inputs = pairing_inputs()
    return PairBuilder(settings, 3).build(inputs, exclusions_for(inputs))


def test_a_build_survives_a_write_and_a_read(tmp_path: Path) -> None:
    build = small_build()
    store = PairingStore(tmp_path / "pairs")
    store.write(build)
    assert store.read_pairs().equals(build.pairs)
    assert store.read_ruleset_partitions().equals(build.ruleset_partitions)
    assert store.read_message_partitions().equals(build.message_partitions)
    assert store.read_manifest() == build.manifest
    assert isinstance(store.read_manifest(), PairsManifest)


def test_a_frame_that_breaks_its_schema_leaves_no_file(tmp_path: Path) -> None:
    build = small_build()
    broken = PairBuild(
        build.pairs.with_columns(role=pl.lit("validation")),
        build.ruleset_partitions,
        build.message_partitions,
        build.manifest,
    )
    store = PairingStore(tmp_path)
    with pytest.raises(MessageSchemaError):
        store.write(broken)
    assert list(tmp_path.iterdir()) == []


def test_a_missing_file_is_an_artifact_error(tmp_path: Path) -> None:
    store = PairingStore(tmp_path)
    with pytest.raises(ArtifactError, match=r"pairs\.parquet"):
        store.read_pairs()
    with pytest.raises(ArtifactError, match=r"pairs_manifest\.json"):
        store.read_manifest()


def test_a_manifest_of_an_older_build_is_an_artifact_error_that_says_to_rerun(
    tmp_path: Path,
) -> None:
    store = PairingStore(tmp_path)
    store.write(small_build())
    path = tmp_path / "pairs_manifest.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    del document["counts"]["left_out_command_only"]
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ArtifactError, match=r"rerun pairs_build"):
        store.read_manifest()


def test_a_file_that_breaks_its_schema_is_never_returned(tmp_path: Path) -> None:
    store = PairingStore(tmp_path)
    store.write(small_build())
    small_build().pairs.drop("parent_text").write_parquet(tmp_path / "pairs.parquet")
    with pytest.raises(MessageSchemaError, match="parent_text"):
        store.read_pairs()


def test_a_replaced_file_leaves_no_temporary_file(tmp_path: Path) -> None:
    store = PairingStore(tmp_path)
    store.write(small_build())
    store.write(small_build())
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "message_partitions.parquet",
        "pairs.parquet",
        "pairs_manifest.json",
        "ruleset_partitions.parquet",
    ]
