from pathlib import Path

import polars as pl
import pytest

from banhammer.labeling import DEV_DRAW_FILE_NAME
from banhammer.training_data import TrainingDataBuildError, TrainingDataSources
from training_data_scenario import message_id
from training_data_workspace import DEV_PAIR, write_workspace


def test_every_input_is_read_from_its_own_store(tmp_path: Path) -> None:
    inputs = TrainingDataSources(write_workspace(tmp_path)).read()
    assert inputs.pairs.height == 42
    assert inputs.sampling.height == 18
    assert set(inputs.dev_pair_ids) == {DEV_PAIR}
    assert set(inputs.human) == {DEV_PAIR}
    assert {ruleset.ruleset_id for ruleset in inputs.rulesets} == {"alpha", "beta", "gamma"}
    assert inputs.channels.columns == ["message_id", "channel_id"]
    assert inputs.labels.height == 18
    assert inputs.extras == ()


def test_only_the_messages_of_the_pairs_are_read(tmp_path: Path) -> None:
    where = write_workspace(tmp_path)
    pool = where.enriched_dir / "messages.parquet"
    extra = pl.DataFrame({"message_id": ["discord:0123456789abcdef:zz"], "text": ["<other>"]})
    pl.concat([pl.read_parquet(pool), extra]).write_parquet(pool)
    inputs = TrainingDataSources(where).read()
    assert "discord:0123456789abcdef:zz" not in inputs.messages["message_id"].to_list()
    assert message_id(1, 1) in inputs.messages["message_id"].to_list()
    assert inputs.messages.height == 6


def test_a_missing_dev_draw_stops_the_read(tmp_path: Path) -> None:
    where = write_workspace(tmp_path)
    (where.draw_dir / DEV_DRAW_FILE_NAME).unlink()
    with pytest.raises(TrainingDataBuildError, match="dev draw"):
        TrainingDataSources(where).read()


def test_an_empty_owner_label_file_gives_no_human_labels(tmp_path: Path) -> None:
    where = write_workspace(tmp_path, owner_label_on_dev_pair=False)
    assert TrainingDataSources(where).read().human == {}
