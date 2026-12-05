import ast
import importlib
import importlib.util
import inspect
import pkgutil
import re
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

import banhammer.evaluation
import banhammer.labeling
import banhammer.messages
import banhammer.models
import banhammer.pairing
import banhammer.rules
import banhammer.stages
import banhammer.training_data
from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.core.settings import StageParams

REPO_ROOT = Path(__file__).resolve().parents[2]
STAGES_PACKAGE = banhammer.stages.__name__
NOT_IN_THE_PIPELINE = {"evaluation_report", "evaluation_synthetic", "labeling_stepb_bakeoff"}
COMMAND = re.compile(rf"^python -m ({re.escape(STAGES_PACKAGE)}\.\w+)$")
INTERPOLATION = re.compile(r"\$\{([^}]+)\}")
PIPELINE_SECTIONS = (
    "rules",
    "messages",
    "embedder",
    "pairing",
    "labeling",
    "stage1",
    "pilot",
    "dev_export",
    "hit_bakeoff",
    "presort",
    "power",
    "mining",
    "external",
    "enrichment",
    "training_data",
    "synthetic_check",
)
FILE_NAMES = {
    getattr(package, name)
    for package in (
        banhammer.rules,
        banhammer.messages,
        banhammer.pairing,
        banhammer.labeling,
        banhammer.evaluation,
        banhammer.models,
        banhammer.training_data,
    )
    for name in package.__all__
    if name.endswith("_FILE_NAME")
}


def load_yaml(name: str) -> dict[str, Any]:
    document: dict[str, Any] = yaml.safe_load((REPO_ROOT / name).read_text(encoding="utf-8"))
    return document


PIPELINE = load_yaml("dvc.yaml")["stages"]
PARAMS = load_yaml(PARAMS_FILE_NAME)
STAGE_NAMES = sorted(PIPELINE)


def lookup(document: dict[str, Any], dotted: str) -> object:
    value: object = document
    for part in dotted.split("."):
        assert isinstance(value, dict)
        assert part in value, f"{dotted} is not in {PARAMS_FILE_NAME}"
        value = value[part]
    return value


def leaves(prefix: str, value: object) -> Iterator[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield from leaves(f"{prefix}.{key}", child)
    else:
        yield prefix


def stage_module(stage: str) -> ModuleType:
    match = COMMAND.match(str(PIPELINE[stage]["cmd"]))
    assert match, f"{stage}: cmd must be `python -m {STAGES_PACKAGE}.<module>`"
    return importlib.import_module(match.group(1))


def entries(stage: str, field: str) -> list[str]:
    declared = PIPELINE[stage].get(field, [])
    assert isinstance(declared, list)
    return [next(iter(item)) if isinstance(item, dict) else item for item in declared]


def produced_entries(stage: str) -> list[str]:
    return [*entries(stage, "outs"), *entries(stage, "metrics")]


def resolve(path: str) -> str:
    return INTERPOLATION.sub(lambda match: str(lookup(PARAMS, match.group(1))), path)


def produced_paths() -> set[str]:
    return {resolve(out) for stage in PIPELINE for out in produced_entries(stage)}


def test_the_pipeline_has_a_stage_for_every_entry_point_module() -> None:
    modules = {module.name for module in pkgutil.iter_modules(banhammer.stages.__path__)}
    assert modules - NOT_IN_THE_PIPELINE == set(STAGE_NAMES)
    assert modules >= NOT_IN_THE_PIPELINE


@pytest.mark.parametrize("stage", STAGE_NAMES)
def test_every_stage_runs_the_module_of_its_own_name(stage: str) -> None:
    match = COMMAND.match(str(PIPELINE[stage]["cmd"]))
    assert match, f"{stage}: cmd must be `python -m {STAGES_PACKAGE}.<module>`"
    assert match.group(1) == f"{STAGES_PACKAGE}.{stage}"
    assert importlib.util.find_spec(match.group(1)) is not None


@pytest.mark.parametrize("stage", STAGE_NAMES)
def test_the_declared_params_are_exactly_the_keys_the_stage_reads(stage: str) -> None:
    declared = entries(stage, "params")
    read = stage_module(stage).Params.read_keys()
    assert len(declared) == len(set(declared)), f"{stage}: a param is declared twice"
    assert set(declared) - read == set(), f"{stage}: declared but not read"
    assert read - set(declared) == set(), f"{stage}: read but not declared"


@pytest.mark.parametrize("stage", STAGE_NAMES)
def test_the_params_a_stage_reads_exist_in_the_params_file(stage: str) -> None:
    for key in stage_module(stage).Params.read_keys():
        lookup(PARAMS, key)


def imported_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.update(alias.name for alias in node.names)
            names.add(node.module or "")
    return names


def called_names(tree: ast.Module) -> set[str]:
    return {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }


@pytest.mark.parametrize("stage", STAGE_NAMES)
def test_a_stage_reads_its_params_only_through_its_params_class(stage: str) -> None:
    module = stage_module(stage)
    assert issubclass(module.Params, StageParams)
    tree = ast.parse(Path(inspect.getfile(module)).read_text(encoding="utf-8"))
    assert not imported_names(tree) & {"yaml", "ParamsFile", "PARAMS_FILE_NAME"}
    assert not called_names(tree) & {"open", "ParamsFile", "safe_load"}
    main = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    starts = [
        call
        for call in ast.walk(main)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == "start_stage"
    ]
    assert [[arg.id for arg in call.args if isinstance(arg, ast.Name)] for call in starts] == [
        ["Params"]
    ]


@pytest.mark.parametrize("stage", STAGE_NAMES)
def test_the_params_that_build_a_path_are_declared_params_of_the_stage(stage: str) -> None:
    paths = [*entries(stage, "deps"), *produced_entries(stage)]
    interpolated = {key for path in paths for key in INTERPOLATION.findall(path)}
    assert interpolated <= set(entries(stage, "params"))


@pytest.mark.parametrize("stage", STAGE_NAMES)
def test_file_names_in_deps_and_outs_are_the_constants_of_the_code(stage: str) -> None:
    for path in [*entries(stage, "deps"), *produced_entries(stage)]:
        if INTERPOLATION.match(path):
            name = Path(INTERPOLATION.sub("", path).removeprefix("/")).name
            assert not name or name in FILE_NAMES, f"{stage}: {path} is not a known file name"


def is_available(path: str, root: Path = REPO_ROOT) -> bool:
    """A dep exists, or is tracked by DVC through the pointer `<path>.dvc` beside it."""
    return (root / path).exists() or (root / f"{path}.dvc").exists()


@pytest.mark.parametrize("stage", STAGE_NAMES)
def test_every_dep_is_the_out_of_a_stage_or_exists(stage: str) -> None:
    for dep in entries(stage, "deps"):
        path = resolve(dep)
        assert path in produced_paths() or is_available(path), f"{stage}: no {path}"


def test_a_dep_tracked_by_a_dvc_pointer_is_available_without_the_file(tmp_path: Path) -> None:
    (tmp_path / "data").mkdir()
    assert not is_available("data/input.jsonl", tmp_path)
    (tmp_path / "data" / "input.jsonl.dvc").write_text("outs: []\n", encoding="utf-8")
    assert is_available("data/input.jsonl", tmp_path)
    (tmp_path / "data" / "other.jsonl").write_text("", encoding="utf-8")
    assert is_available("data/other.jsonl", tmp_path)


def test_the_synthetic_input_is_the_file_or_its_dvc_pointer() -> None:
    path = resolve("${synthetic_check.input_dir}/synthetic_examples.jsonl")
    assert path == "data/synthetic/synthetic_examples.jsonl"
    assert is_available(path)


@pytest.mark.parametrize("stage", STAGE_NAMES)
def test_a_stage_depends_on_its_own_module(stage: str) -> None:
    module = f"src/{STAGES_PACKAGE.replace('.', '/')}/{stage}.py"
    assert module in entries(stage, "deps")


def test_the_invariant_stage_depends_on_every_artifact_of_the_build_stage() -> None:
    built = set(entries("pairs_build", "outs"))
    assert built <= set(entries("split_invariants", "deps"))


@pytest.mark.parametrize("stage", ["pairs_build", "split_invariants"])
def test_the_pairing_stages_depend_on_the_command_flags_and_the_labeling_code(stage: str) -> None:
    assert "${labeling.output_dir}/command_flags.parquet" in entries(stage, "deps")
    assert "src/banhammer/labeling" in entries(stage, "deps")


def test_the_invariant_stage_depends_on_the_sources_of_the_build_stage_except_raw() -> None:
    sources = {
        dep
        for dep in entries("pairs_build", "deps")
        if INTERPOLATION.match(dep) and "raw_messages" not in dep
    }
    assert sources <= set(entries("split_invariants", "deps"))


def test_the_power_stage_declares_its_report_and_its_metrics_file() -> None:
    directory = "${power.output_dir}"
    assert entries("power_simulation", "outs") == [
        f"{directory}/{banhammer.evaluation.POWER_REPORT_FILE_NAME}"
    ]
    assert entries("power_simulation", "metrics") == [
        f"{directory}/{banhammer.evaluation.POWER_METRICS_FILE_NAME}"
    ]


def test_the_training_data_stage_writes_what_fold_main_reads_and_waits_for_its_inputs() -> None:
    directory = "${training.data_dir}"
    assert entries("training_data_build", "outs") == [
        f"{directory}/{banhammer.models.EXAMPLES_FILE_NAME}",
        f"{directory}/{banhammer.models.RULESETS_FILE_NAME}",
    ]
    assert entries("training_data_build", "metrics") == [
        f"{directory}/{banhammer.training_data.TRAINING_DATA_REPORT_FILE_NAME}"
    ]
    assert {
        "${enrichment.output_dir}/enrichment_invariants_report.json",
        "${enrichment.output_dir}/pair_sampling.parquet",
        "${stepb_labelling.output_dir}/stepb_labels.parquet",
        "${dev_export.draw_dir}/dev_draw.jsonl",
        "${dev_export.draw_dir}/dev_human_labels.jsonl",
    } <= set(entries("training_data_build", "deps"))


def test_no_two_stages_write_the_same_path() -> None:
    outs = [resolve(out) for stage in PIPELINE for out in produced_entries(stage)]
    assert len(outs) == len(set(outs))


@pytest.mark.parametrize("stage", STAGE_NAMES)
def test_a_stage_that_names_a_mapping_key_reads_that_key_itself(stage: str) -> None:
    read = stage_module(stage).Params.read_keys()
    mappings = [key for key in entries(stage, "params") if isinstance(lookup(PARAMS, key), dict)]
    assert set(mappings) <= read, f"{stage}: a mapping is declared but not read whole"


@pytest.mark.parametrize("section", PIPELINE_SECTIONS)
def test_every_key_of_a_pipeline_section_is_read_by_some_stage(section: str) -> None:
    read = {key for stage in STAGE_NAMES for key in entries(stage, "params")}
    read_whole = {key for key in read if isinstance(lookup(PARAMS, key), dict)}
    uncovered = [
        leaf
        for leaf in leaves(section, PARAMS[section])
        if leaf not in read and not any(leaf.startswith(f"{key}.") for key in read_whole)
    ]
    assert uncovered == []


LABELING_STAGES = (
    "labeling_stage1",
    "labeling_dev_export",
    "labeling_hit_bakeoff",
    "labeling_pilot_export",
)


def test_the_stage1_labelling_waits_for_the_enriched_invariants_and_the_pilot_for_its_labels() -> (
    None
):
    for stage in ("labeling_stage1", "labeling_hit_bakeoff"):
        assert "${enrichment.output_dir}/enrichment_invariants_report.json" in entries(
            stage, "deps"
        )
    assert "${stage1.output_dir}/stage1_labels.parquet" in entries("labeling_pilot_export", "deps")


@pytest.mark.parametrize("stage", LABELING_STAGES)
def test_the_labelling_stages_read_the_enriched_pool_and_both_files_of_stripped_commands(
    stage: str,
) -> None:
    deps, params = entries(stage, "deps"), entries(stage, "params")
    for name in ("messages.parquet", "pairs.parquet"):
        assert f"${{enrichment.output_dir}}/{name}" in deps
    assert "${labeling.output_dir}/command_texts.parquet" in deps
    assert "${enrichment.commands_dir}/command_texts.parquet" in deps
    assert {"enrichment.output_dir", "enrichment.commands_dir"} <= set(params)
    assert not [dep for dep in deps if dep.startswith(("${messages.", "${pairing."))]
    assert not [key for key in params if key.startswith(("messages.", "pairing."))]


def test_the_pilot_export_reads_the_sampling_design_of_the_enriched_pairs() -> None:
    assert "${enrichment.output_dir}/pair_sampling.parquet" in entries(
        "labeling_pilot_export", "deps"
    )


def test_the_cache_of_the_verdict_prompt_persists_and_its_metrics_are_a_dvc_metrics_file() -> None:
    calls = PIPELINE["labeling_stage1"]["outs"][1]
    assert calls == {"${labeling.cache_dir}/verdict_calls.jsonl": {"persist": True}}
    assert entries("labeling_stage1", "metrics") == ["${stage1.output_dir}/stage1_metrics.json"]


def test_the_pilot_export_waits_for_the_dev_draw_it_leaves_out() -> None:
    assert "${pilot.review_dir}/dev/dev_ids.jsonl" in entries("labeling_pilot_export", "deps")
    assert "${pilot.review_dir}/dev/dev_ids.jsonl" in entries("labeling_dev_export", "outs")
    assert "${stage1.output_dir}/stage1_labels.parquet" in entries("labeling_dev_export", "deps")


def test_the_dev_files_that_go_to_the_review_area_are_in_the_ignored_directory() -> None:
    review = [
        Path(resolve(out))
        for out in entries("labeling_dev_export", "outs")
        if out.startswith("${pilot.review_dir}")
    ]
    assert len(review) == 2
    assert all(Path("review/messages/pilot") in path.parents for path in review)


def test_the_tracked_mirror_of_the_dev_draw_is_an_uncached_persisted_out() -> None:
    tracked = "${dev_export.draw_dir}/dev_draw.jsonl"
    declared = {
        next(iter(item)): item[next(iter(item))]
        for item in PIPELINE["labeling_dev_export"]["outs"]
        if isinstance(item, dict)
    }
    assert declared[tracked] == {"cache": False, "persist": True}
    assert Path("review/messages/pilot") not in Path(resolve(tracked)).parents
    assert declared["${pilot.review_dir}/dev/dev_ids.jsonl"] == {"persist": True}
    assert declared["${pilot.review_dir}/dev/dev_export.jsonl"] == {"persist": True}


def test_every_pilot_file_that_goes_to_the_review_area_is_in_the_ignored_directory() -> None:
    ignored = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "/review/messages/pilot/" in ignored
    review = [
        Path(resolve(out))
        for out in entries("labeling_pilot_export", "outs")
        if out.startswith("${pilot.review_dir}")
    ]
    assert len(review) == 3
    assert all(Path("review/messages/pilot") in path.parents for path in review)


def test_the_hosted_labelling_declares_its_switches_and_the_stage1_metrics_it_checks() -> None:
    assert {
        "stepb_labelling.send_pairs_to_openrouter",
        "openrouter.start_new_ledger",
    } <= set(entries("labeling_stepb", "params"))
    assert "${stage1.output_dir}/stage1_metrics.json" in entries("labeling_stepb", "deps")


def test_the_synthetic_check_declares_its_switch_its_input_and_its_outputs() -> None:
    assert {
        "synthetic_check.send_pairs_to_openrouter",
        "openrouter.start_new_ledger",
    } <= set(entries("labeling_synthetic_check", "params"))
    assert "${synthetic_check.input_dir}/synthetic_examples.jsonl" in entries(
        "labeling_synthetic_check", "deps"
    )
    assert entries("labeling_synthetic_check", "outs") == [
        "${synthetic_check.output_dir}/synthetic_kept.jsonl",
        "${synthetic_check.output_dir}/synthetic_dropped.jsonl",
    ]
    assert entries("labeling_synthetic_check", "metrics") == [
        "${synthetic_check.output_dir}/synthetic_check_metrics.json"
    ]


def test_the_synthetic_check_shares_the_ledger_of_the_hosted_labelling_without_declaring_it() -> (
    None
):
    ledger = "${labeling.cache_dir}/stepb_bakeoff_calls.jsonl"
    assert ledger in entries("labeling_stepb", "outs")
    assert ledger not in produced_entries("labeling_synthetic_check")
    assert ledger not in entries("labeling_synthetic_check", "deps")


def test_the_training_data_build_waits_for_the_kept_synthetic_examples() -> None:
    assert "${synthetic_check.output_dir}/synthetic_kept.jsonl" in entries(
        "training_data_build", "deps"
    )
    assert "synthetic_check.output_dir" in entries("training_data_build", "params")
