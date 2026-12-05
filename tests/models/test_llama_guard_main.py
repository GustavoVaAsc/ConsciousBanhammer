import argparse
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from pydantic import ValidationError

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.models import llama_guard_main
from banhammer.models.constants import RUN_LOG_FILE_NAME, TIMING_FILE_NAME
from banhammer.models.errors import UnpinnedEncoderError
from banhammer.models.guard_input_builder import GuardInputBuilder
from banhammer.models.guard_settings import LlamaGuardSettings
from banhammer.models.run_record import RunRecord
from models_guard import PARAMS, guard_settings

REPOSITORY = Path(__file__).resolve().parents[2]
PLACEHOLDER_REVISION = "0" * 40


def test_the_entry_point_reads_exactly_the_sections_it_declares() -> None:
    keys = llama_guard_main.Params.read_keys()
    assert {key.split(".")[0] for key in keys} == {"core", "training", "llama_guard"}
    assert "llama_guard.training.learning_rate" in keys
    assert "llama_guard.model.revision" in keys
    assert "training.validation.ruleset_share" in keys
    assert "training.learning_rate" not in keys


def test_every_key_of_the_params_section_is_read_and_the_section_loads() -> None:
    read = {
        key.removeprefix("llama_guard.")
        for key in llama_guard_main.Params.read_keys()
        if key.startswith("llama_guard.")
    }

    def leaves(prefix: str, value: object) -> set[str]:
        if isinstance(value, dict):
            return {leaf for key, item in value.items() for leaf in leaves(f"{prefix}{key}.", item)}
        return {prefix.removesuffix(".")}

    assert leaves("", PARAMS["llama_guard"]) == read


def placeholder_params_directory(directory: Path) -> Path:
    text = (REPOSITORY / PARAMS_FILE_NAME).read_text(encoding="utf-8")
    pinned = PARAMS["llama_guard"]["model"]["revision"]
    assert pinned in text
    (directory / PARAMS_FILE_NAME).write_text(
        text.replace(pinned, PLACEHOLDER_REVISION), encoding="utf-8"
    )
    return directory


def test_a_placeholder_revision_is_refused_before_any_gpu_use_in_every_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(placeholder_params_directory(tmp_path))
    modes = (
        ["--fold", "1"],
        ["--download"],
        ["--benchmark", "--fold", "1"],
        ["--smoke", "--fold", "1"],
        ["--all-data"],
    )
    for arguments in modes:
        with pytest.raises(UnpinnedEncoderError, match="pinned"):
            llama_guard_main.main(arguments)


def test_a_mode_that_needs_a_fold_without_one_is_a_usage_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(REPOSITORY)
    with pytest.raises(SystemExit):
        llama_guard_main.main(["--smoke"])
    with pytest.raises(SystemExit):
        llama_guard_main.main([])
    with pytest.raises(SystemExit):
        llama_guard_main.main(["--smoke", "--benchmark", "--fold", "1"])


def test_all_data_is_refused_with_a_fold_or_with_another_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(REPOSITORY)
    for arguments in (
        ["--fold", "1", "--all-data"],
        ["--all-data", "--benchmark"],
        ["--all-data", "--download"],
        ["--all-data", "--check-gpu"],
    ):
        with pytest.raises(SystemExit):
            llama_guard_main.main(arguments)


def test_the_settings_have_no_defaults_and_refuse_unknown_values() -> None:
    values = dict(PARAMS["llama_guard"])
    del values["max_hours"]
    with pytest.raises(ValidationError):
        LlamaGuardSettings.model_validate(values)
    with pytest.raises(ValidationError):
        LlamaGuardSettings.model_validate(
            values
            | {"max_hours": 1.0, "quantization": {**values["quantization"], "quant_type": "int4"}}
        )
    assert guard_settings().training_hours == pytest.approx(2.0)


def probe_run(tmp_path: Path, **flags: object):
    pytest.importorskip("peft")
    from banhammer.models.guard_adapter import attach_lora  # noqa: PLC0415
    from guard_tiny import llama_tokenizer, tiny_llama  # noqa: PLC0415
    from models_guard import (  # noqa: PLC0415
        CONTEXT_TOKENS,
        split_settings,
        synthetic_data,
        vocabulary,
    )

    guard = guard_settings(
        benchmark_steps=2, benchmark_scoring_batches=1, smoke_steps=2, smoke_pairs=4
    )
    params = SimpleNamespace(
        llama_guard=guard, training=split_settings(), core=SimpleNamespace(seed=7)
    )
    arguments = argparse.Namespace(fold=[1], price_per_hour=0.5, smoke=False, benchmark=False)
    for name, value in flags.items():
        setattr(arguments, name, value)
    builder = GuardInputBuilder(llama_tokenizer(), vocabulary(), 700, CONTEXT_TOKENS)
    parts = (builder, lambda: attach_lora(tiny_llama(), guard.lora), torch.device("cpu"))
    llama_guard_main._probe(
        arguments, params, parts, (synthetic_data(), tmp_path, RunRecord(price_per_hour=0.5))
    )


def test_a_benchmark_keeps_its_report_log_and_timing_in_its_own_directory(tmp_path: Path) -> None:
    probe_run(tmp_path, benchmark=True)
    directory = tmp_path / "benchmark"
    for name in ("benchmark.json", RUN_LOG_FILE_NAME, TIMING_FILE_NAME):
        assert (directory / name).is_file(), name


def test_a_smoke_run_keeps_its_report_log_and_timing_in_the_fold_directory(tmp_path: Path) -> None:
    probe_run(tmp_path, smoke=True)
    directory = tmp_path / "qlora-smoke" / "fold_1"
    for name in (RUN_LOG_FILE_NAME, TIMING_FILE_NAME, "fold_report.json"):
        assert (directory / name).is_file(), name
    assert (tmp_path / "qlora-smoke" / "smoke_report.json").is_file()
