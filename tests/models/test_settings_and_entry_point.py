from pathlib import Path

import pytest
import torch
import yaml
from pydantic import ValidationError

from banhammer.core.constants import PARAMS_FILE_NAME, PICKLE_ONLY_WEIGHTS
from banhammer.models import BenchmarkSettings, LengthProfile, ModelsSettings, throughput_main
from banhammer.models.settings import EncoderSpec
from models_tiny import tiny_encoder

CPU = torch.device("cpu")
REPOSITORY = Path(__file__).resolve().parents[2]
PARAMS = yaml.safe_load((REPOSITORY / PARAMS_FILE_NAME).read_text(encoding="utf-8"))


def test_the_repository_params_fill_the_models_and_benchmark_settings() -> None:
    models = ModelsSettings.model_validate(PARAMS["models"])
    benchmark = BenchmarkSettings.model_validate(PARAMS["benchmark"])
    assert models.layout.max_length == 512
    assert models.layout.context_max_tokens == 128
    assert benchmark.torch_dtype == torch.float32
    assert benchmark.torch_autocast_dtype == torch.bfloat16
    assert benchmark.violation_share == 0.3


def test_every_d26_encoder_is_listed_and_pinned() -> None:
    benchmark = BenchmarkSettings.model_validate(PARAMS["benchmark"])
    listed = {spec.model: spec.is_pinned for spec in benchmark.encoders}
    assert set(listed) == {
        "FacebookAI/xlm-roberta-base",
        "microsoft/mdeberta-v3-base",
        "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
        "jhu-clsp/mmBERT-base",
        "FacebookAI/xlm-roberta-large",
    }
    assert all(listed.values())


def test_mdeberta_models_load_with_eager_attention_and_the_others_with_sdpa() -> None:
    benchmark = BenchmarkSettings.model_validate(PARAMS["benchmark"])
    attention = {spec.model: spec.attention for spec in benchmark.encoders}
    assert {model for model, kind in attention.items() if kind == "eager"} == {
        "microsoft/mdeberta-v3-base",
        "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
    }
    assert set(attention.values()) == {"eager", "sdpa"}


@pytest.mark.parametrize("directory", ["/etc/converted", "../converted", "data/../../x"])
def test_the_converted_directory_must_be_relative_and_stay_inside(directory: str) -> None:
    with pytest.raises(ValidationError, match="converted_dir"):
        BenchmarkSettings.model_validate({**PARAMS["benchmark"], "converted_dir": directory})


def test_an_unknown_attention_implementation_is_rejected() -> None:
    with pytest.raises(ValidationError, match="attention"):
        EncoderSpec(model="org/m", revision="a" * 40, attention="flash")


def test_the_pickle_only_pins_name_the_same_commits_as_params() -> None:
    benchmark = BenchmarkSettings.model_validate(PARAMS["benchmark"])
    revisions = {spec.model: spec.revision for spec in benchmark.encoders}
    for model, pin in PICKLE_ONLY_WEIGHTS.items():
        if model in revisions:
            assert revisions[model] == pin.revision


def test_the_lengths_must_be_positive() -> None:
    with pytest.raises(ValidationError, match="at least 1"):
        LengthProfile(message=(0,), parent=(0,), rule=(1,))
    with pytest.raises(ValidationError, match="negative"):
        LengthProfile(message=(1,), parent=(-1,), rule=(1,))


def test_a_revision_must_be_a_full_commit_hash() -> None:
    with pytest.raises(ValidationError):
        EncoderSpec(model="org/m", revision="main", attention="sdpa")


def test_an_unknown_dtype_is_rejected() -> None:
    document = {**PARAMS["benchmark"], "dtype": "int4"}
    with pytest.raises(ValidationError, match="dtype"):
        BenchmarkSettings.model_validate(document)


def test_the_entry_point_reads_exactly_the_sections_it_declares() -> None:
    keys = throughput_main.Params.read_keys()
    assert {key.split(".")[0] for key in keys} == {"core", "models", "benchmark"}
    assert "core.seed" in keys
    assert "benchmark.lengths.message" in keys


def test_the_entry_point_runs_the_benchmark_of_the_named_encoder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    params = dict(PARAMS)
    benchmark = {
        **PARAMS["benchmark"],
        "output_dir": str(tmp_path / "out"),
        "converted_dir": "converted",
        "steps": 2,
        "warmup_steps": 0,
        "dtype": "float32",
        "messages_per_step": 2,
        "items_per_message": 2,
        "encoders": [{"model": "org/tiny", "revision": "b" * 40, "attention": "sdpa"}],
    }
    params["benchmark"] = benchmark
    (tmp_path / PARAMS_FILE_NAME).write_text(yaml.safe_dump(params), encoding="utf-8")
    snapshot = tmp_path / "snapshot"
    tiny_encoder().save_pretrained(snapshot, safe_serialization=True)
    monkeypatch.setattr(
        "banhammer.models.encoder_loader.download_snapshot", lambda _model, _revision: snapshot
    )
    monkeypatch.setattr(
        "banhammer.models.throughput_main.seed_and_select_device", lambda _settings: CPU
    )
    monkeypatch.chdir(tmp_path)
    throughput_main.main(["org/tiny"])
    assert (tmp_path / "out" / "throughput_org-tiny.json").is_file()
