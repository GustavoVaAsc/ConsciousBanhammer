import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.labeling import SyntheticExampleError, SyntheticStore
from banhammer.models import EXAMPLES_FILE_NAME, RULESETS_FILE_NAME, TrainingDataStore
from banhammer.stages import training_data_build
from banhammer.training_data import TRAINING_DATA_REPORT_FILE_NAME
from synthetic_double import example
from training_data_workspace import write_workspace

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def workspace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    document: dict[str, Any] = yaml.safe_load(
        (REPO_ROOT / PARAMS_FILE_NAME).read_text(encoding="utf-8")
    )
    document["enrichment"] |= {"output_dir": "enriched", "commands_dir": "mined_commands"}
    document["labeling"]["output_dir"] = "frozen_commands"
    document["rules"]["output_dir"] = "rules"
    document["stepb_labelling"]["output_dir"] = "stepb"
    document["synthetic_check"]["output_dir"] = "synthetic"
    document["dev_export"]["draw_dir"] = "review/messages"
    document["training"]["data_dir"] = "training_data"
    (tmp_path / PARAMS_FILE_NAME).write_text(yaml.safe_dump(document), encoding="utf-8")
    write_workspace(tmp_path)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_the_stage_builds_the_files_fold_main_reads(workspace: Path) -> None:
    training_data_build.main()
    directory = workspace / "training_data"
    assert {path.name for path in directory.iterdir()} == {
        EXAMPLES_FILE_NAME,
        RULESETS_FILE_NAME,
        TRAINING_DATA_REPORT_FILE_NAME,
    }
    data = TrainingDataStore().read(directory)
    assert data.folds == (1, 2, 3)
    assert all(data.fold(fold).train and data.fold(fold).test for fold in data.folds)


def test_the_stage_trains_on_the_synthetic_examples_the_panel_kept_with_their_parent(
    workspace: Path,
) -> None:
    SyntheticStore(workspace / "synthetic").write_kept(
        [example("b01-001", ruleset="beta", parent="<parent>"), example("b01-002", ruleset="alpha")]
    )
    training_data_build.main()
    directory = workspace / "training_data"
    report = json.loads((directory / TRAINING_DATA_REPORT_FILE_NAME).read_text(encoding="utf-8"))
    assert report["synthetic_examples"] == 2
    assert report["rows_by_source"]["synthetic"] == 4
    rows = [
        item
        for item in TrainingDataStore().read(directory).examples
        if item.pair_id.startswith(("beta|synthetic-", "alpha|synthetic-"))
    ]
    parents = {item.pair_id: item.message.parent for item in rows}
    assert parents == {"beta|synthetic-b01-001": "<parent>", "alpha|synthetic-b01-002": None}
    assert {item.verdict.value for item in rows} == {"V2"}
    assert {item.severity for item in rows} == {2}


def test_a_missing_file_of_kept_synthetic_examples_stops_the_stage(workspace: Path) -> None:
    (workspace / "synthetic" / "synthetic_kept.jsonl").unlink()
    with pytest.raises(SyntheticExampleError, match="does not exist"):
        training_data_build.main()
    assert not (workspace / "training_data").exists()


def test_the_stage_reads_only_the_locations_it_declares() -> None:
    assert training_data_build.Params.read_keys() == {
        "dev_export.draw_dir",
        "enrichment.commands_dir",
        "enrichment.output_dir",
        "labeling.output_dir",
        "rules.output_dir",
        "stepb_labelling.output_dir",
        "synthetic_check.output_dir",
        "training.data_dir",
        "training_data.max_unlabelled_fraction",
    }
