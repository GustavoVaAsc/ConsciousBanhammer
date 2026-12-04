import json
from pathlib import Path

import polars as pl
import pytest

from banhammer.labeling import (
    STEPB_LABELLING_METRICS_FILE_NAME,
    STEPB_LABELS_FILE_NAME,
    STEPB_SPOT_CHECK_FILE_NAME,
    SpotCheckGroup,
    SpotCheckItem,
    StepBLabellingStore,
    labels_frame,
    pass_label,
)
from banhammer.messages import MessageSchemaError
from stepb_double import provenance

PROVENANCE = provenance()


def test_the_labels_are_written_as_parquet_and_read_back_validated(tmp_path: Path) -> None:
    store = StepBLabellingStore(tmp_path / "out")
    frame = labels_frame([pass_label("alpha|m1"), pass_label("alpha|m2")], PROVENANCE)
    path = store.write_labels(frame)
    assert path == tmp_path / "out" / STEPB_LABELS_FILE_NAME
    assert store.read_labels().equals(frame)


def test_labels_that_break_the_schema_are_never_written(tmp_path: Path) -> None:
    store = StepBLabellingStore(tmp_path / "out")
    broken = labels_frame([pass_label("alpha|m1")], PROVENANCE).with_columns(
        pl.lit("V3").alias("verdict")
    )
    with pytest.raises(MessageSchemaError):
        store.write_labels(broken)
    assert not (tmp_path / "out" / STEPB_LABELS_FILE_NAME).exists()


def test_the_spot_check_queue_is_one_json_line_per_pair_in_rank_order(tmp_path: Path) -> None:
    store = StepBLabellingStore(tmp_path)
    items = [
        SpotCheckItem(pair_id="alpha|m2", group=SpotCheckGroup.DISAGREE, rank=1),
        SpotCheckItem(pair_id="alpha|m1", group=SpotCheckGroup.AGREE, rank=2),
    ]
    path = store.write_spot_check(items)
    assert path == tmp_path / STEPB_SPOT_CHECK_FILE_NAME
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert lines == [
        {"pair_id": "alpha|m2", "group": "disagree", "rank": 1},
        {"pair_id": "alpha|m1", "group": "agree", "rank": 2},
    ]
    assert store.read_spot_check() == tuple(items)


def test_an_empty_queue_is_an_empty_file(tmp_path: Path) -> None:
    store = StepBLabellingStore(tmp_path)
    assert store.write_spot_check([]).read_text(encoding="utf-8") == ""
    assert store.read_spot_check() == ()


def test_the_metrics_file_has_the_name_of_the_constant(tmp_path: Path) -> None:
    assert (
        StepBLabellingStore(tmp_path).metrics_path == tmp_path / STEPB_LABELLING_METRICS_FILE_NAME
    )
