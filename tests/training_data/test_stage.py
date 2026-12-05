import json
from pathlib import Path

import pytest

from banhammer.labeling import DEV_DRAW_FILE_NAME
from banhammer.models import EXAMPLES_FILE_NAME, RULESETS_FILE_NAME, ExampleRole, TrainingDataStore
from banhammer.training_data import (
    TRAINING_DATA_REPORT_FILE_NAME,
    TrainingDataBuildError,
    TrainingDataReport,
    TrainingDataSources,
    TrainingDataStage,
)
from training_data_scenario import make_builder, message_id, pair_id
from training_data_workspace import DEV_PAIR, ruleset_count, write_workspace


def run(root: Path, out: Path) -> TrainingDataReport:
    return TrainingDataStage(
        TrainingDataSources(write_workspace(root)), make_builder(), TrainingDataStore(), out
    ).run()


def test_the_stage_writes_the_contract_files_and_the_report(tmp_path: Path) -> None:
    out = tmp_path / "training_data"
    report = run(tmp_path / "in", out)
    assert (out / EXAMPLES_FILE_NAME).is_file()
    assert (out / RULESETS_FILE_NAME).is_file()
    saved = TrainingDataReport.model_validate_json(
        (out / TRAINING_DATA_REPORT_FILE_NAME).read_text(encoding="utf-8")
    )
    assert saved == report
    data = TrainingDataStore().read(out)
    assert len(data.rulesets) == ruleset_count()
    assert data.folds == (1, 2, 3)
    assert len(data.examples) == report.rows


def test_the_owners_dev_label_overrides_and_the_dev_message_is_not_trained_on(
    tmp_path: Path,
) -> None:
    out = tmp_path / "out"
    report = run(tmp_path / "in", out)
    data = TrainingDataStore().read(out)
    dev_rows = [item for item in data.examples if item.pair_id == DEV_PAIR]
    assert [(item.role, item.verdict.value) for item in dev_rows] == [(ExampleRole.TEST, "V0")]
    on_dev_message = [item for item in data.examples if item.pair_id.endswith(message_id(1, 1))]
    assert {item.role for item in on_dev_message} == {ExampleRole.TEST}
    assert report.dev_pairs == 1
    assert (report.human_labelled_pairs, report.human_disagreements) == (1, 1)
    other = [item for item in data.examples if item.pair_id == pair_id("beta", 2, 1)]
    assert {item.role for item in other} == {ExampleRole.TEST, ExampleRole.TRAIN}


def test_the_report_file_has_counts_and_no_message_text(tmp_path: Path) -> None:
    out = tmp_path / "out"
    run(tmp_path / "in", out)
    text = (out / TRAINING_DATA_REPORT_FILE_NAME).read_text(encoding="utf-8")
    assert "<text" not in text
    assert "<parent" not in text
    assert json.loads(text)["rows"] > 0


def test_without_the_dev_draw_the_stage_stops_before_writing_anything(tmp_path: Path) -> None:
    where = write_workspace(tmp_path / "in")
    (where.draw_dir / DEV_DRAW_FILE_NAME).unlink()
    out = tmp_path / "out"
    with pytest.raises(TrainingDataBuildError, match="dev draw"):
        TrainingDataStage(
            TrainingDataSources(where), make_builder(), TrainingDataStore(), out
        ).run()
    assert not out.exists()
