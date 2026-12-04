import ast
import importlib
import inspect
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.core.settings import StageParams
from banhammer.evaluation import (
    EVALUATION_REPORT_FILE_NAME,
    REPORT_METRICS_FILE_NAME,
    EvaluationReport,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULES = ("evaluation_report", "evaluation_synthetic")
SYNTHETIC_SECTIONS = ("evaluation", "evaluation_synthetic")
SMALL_RESAMPLES = 100


def stage_module(name: str) -> ModuleType:
    return importlib.import_module(f"banhammer.stages.{name}")


def params_document() -> dict[str, Any]:
    document: dict[str, Any] = yaml.safe_load(
        (REPO_ROOT / PARAMS_FILE_NAME).read_text(encoding="utf-8")
    )
    return document


def lookup(document: dict[str, Any], dotted: str) -> object:
    value: Any = document
    for part in dotted.split("."):
        assert part in value, f"{dotted} is not in {PARAMS_FILE_NAME}"
        value = value[part]
    return value


@pytest.mark.parametrize("name", MODULES)
def test_an_entry_point_reads_its_params_through_its_params_class_and_the_keys_exist(
    name: str,
) -> None:
    module = stage_module(name)
    assert issubclass(module.Params, StageParams)
    for key in module.Params.read_keys():
        lookup(params_document(), key)
    tree = ast.parse(Path(inspect.getfile(module)).read_text(encoding="utf-8"))
    calls = [
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    assert calls.count("start_stage") == 1
    assert not {"open", "ParamsFile", "safe_load"} & set(calls)


def test_the_report_stage_reads_every_key_of_its_two_sections_and_its_inputs() -> None:
    keys = stage_module("evaluation_report").Params.read_keys()
    assert {
        "core.seed",
        "rules.output_dir",
        "pairing.output_dir",
        "evaluation_report.output_dir",
        "evaluation_report.predictions_dir",
        "evaluation_report.sampling_dir",
        "evaluation_report.models",
        "evaluation_report.comparisons",
        "evaluation.n_resamples",
    } <= keys


@pytest.fixture(scope="module")
def synthetic_directory(tmp_path_factory: pytest.TempPathFactory) -> Path:
    workdir = tmp_path_factory.mktemp("by-hand")
    document = params_document()
    sections = {name: document[name] for name in SYNTHETIC_SECTIONS}
    sections["evaluation"] = {**sections["evaluation"], "n_resamples": SMALL_RESAMPLES}
    (workdir / PARAMS_FILE_NAME).write_text(yaml.safe_dump(sections), encoding="utf-8")
    return workdir


def test_the_synthetic_tool_writes_a_directory_the_report_stage_runs_from(
    synthetic_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(synthetic_directory)
    stage_module("evaluation_synthetic").main()
    study = synthetic_directory / "data" / "evaluation_synthetic"
    assert (study / PARAMS_FILE_NAME).is_file()
    monkeypatch.chdir(study)
    stage_module("evaluation_report").main()
    text = (study / "report" / EVALUATION_REPORT_FILE_NAME).read_text(encoding="utf-8")
    report = EvaluationReport.model_validate_json(text)
    assert report.weighting.weighted
    assert report.models == (
        "FacebookAI--xlm-roberta-base/rule_conditioned",
        "FacebookAI--xlm-roberta-base/flat",
        "llama-guard/qlora",
    )
    predictions = study / "predictions"
    assert (
        (predictions / "FacebookAI--xlm-roberta-base" / "rule_conditioned" / "fold_1")
        .joinpath("predictions.parquet")
        .is_file()
    )
    metrics = json.loads((study / "report" / REPORT_METRICS_FILE_NAME).read_text(encoding="utf-8"))
    accuracy = metrics["FacebookAI--xlm-roberta-base"]["rule_conditioned"]["accuracy"]
    assert 0.0 <= accuracy <= 1.0
    whole = report.slices.slices[0].result
    assert whole is not None
    assert len(whole.differences) == 2
