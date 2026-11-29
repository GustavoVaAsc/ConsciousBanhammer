from pathlib import Path

import polars as pl
import pytest

from banhammer.messages import MessageSchemaError
from banhammer.pairing import ArtifactError, PairingSources
from pairing_scenario import write_messages, write_rules


@pytest.fixture
def sources(tmp_path: Path) -> PairingSources:
    write_messages(tmp_path / "messages")
    write_rules(tmp_path / "rules")
    return PairingSources(tmp_path / "messages", tmp_path / "rules")


def test_the_sources_give_the_pool_the_rulesets_and_the_clusters(sources: PairingSources) -> None:
    inputs = sources.read()
    assert inputs.messages.columns == [
        "message_id",
        "channel_id",
        "parent_message_id",
        "text",
        "language",
        "dup_group_id",
    ]
    assert inputs.messages.height == 240
    assert inputs.rulesets.height == 6
    assert inputs.clusters["cluster_id"].n_unique() == 7
    assert inputs.raw.collect().height == 240


def test_the_message_columns_are_read_without_the_text(sources: PairingSources) -> None:
    columns = sources.message_columns()
    assert columns.height == 240
    assert columns.columns == ["message_id", "channel_id", "dup_group_id", "language"]


def test_a_missing_rules_file_is_an_artifact_error(tmp_path: Path) -> None:
    write_messages(tmp_path / "messages")
    with pytest.raises(ArtifactError, match=r"rulesets\.parquet"):
        PairingSources(tmp_path / "messages", tmp_path / "rules").read()


def test_a_missing_messages_file_is_an_artifact_error(tmp_path: Path) -> None:
    write_rules(tmp_path / "rules")
    with pytest.raises(ArtifactError, match="messages boundary"):
        PairingSources(tmp_path / "messages", tmp_path / "rules").read()


def test_a_rules_file_that_breaks_its_schema_is_rejected(tmp_path: Path) -> None:
    write_messages(tmp_path / "messages")
    write_rules(tmp_path / "rules")
    path = tmp_path / "rules" / "rulesets.parquet"
    pl.read_parquet(path).with_columns(language=pl.lit("fr")).write_parquet(path)
    with pytest.raises(MessageSchemaError, match="language"):
        PairingSources(tmp_path / "messages", tmp_path / "rules").read()
