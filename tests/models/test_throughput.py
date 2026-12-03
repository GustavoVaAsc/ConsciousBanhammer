import hashlib
import shutil
from pathlib import Path

import pytest
import torch
from transformers import DebertaV2Config, DebertaV2Model

from banhammer.core.constants import PICKLE_WEIGHTS_FILE_NAME, PickleWeightsPin
from banhammer.core.pickle_weights import PickleWeightsConverter
from banhammer.models.encoder_loader import EncoderLoader
from banhammer.models.errors import UnknownEncoderError, UnpinnedEncoderError
from banhammer.models.loaded_encoder import LoadedEncoder
from banhammer.models.settings import BenchmarkSettings, EncoderSpec, LengthProfile
from banhammer.models.throughput import ThroughputBenchmark, ThroughputResult
from banhammer.models.throughput_runner import ThroughputRunner
from models_tiny import BOS_ID, EOS_ID, HIDDEN_SIZE, PAD_ID, models_settings, tiny_encoder

CPU = torch.device("cpu")
PINNED = "a" * 40
UNPINNED = "0" * 40


def benchmark_settings(
    output_dir: Path, steps: int = 3, warmup_steps: int = 1, autocast_dtype: str = "bfloat16"
) -> BenchmarkSettings:
    return BenchmarkSettings(
        output_dir=output_dir,
        converted_dir=Path("converted"),
        encoders=(
            EncoderSpec(model="org/tiny", revision=PINNED, attention="sdpa"),
            EncoderSpec(model="org/unpinned", revision=UNPINNED, attention="sdpa"),
        ),
        steps=steps,
        warmup_steps=warmup_steps,
        messages_per_step=2,
        items_per_message=3,
        learning_rate=0.001,
        dtype="float32",
        autocast_dtype=autocast_dtype,
        violation_share=0.3,
        lengths=LengthProfile(message=(4, 8), parent=(0, 4), rule=(3, 5)),
    )


def loader(settings: BenchmarkSettings, directory: Path) -> EncoderLoader:
    return EncoderLoader(settings, PickleWeightsConverter(directory / "converted"))


def tiny_loaded(model_id: str = "org/tiny") -> LoadedEncoder:
    encoder = tiny_encoder()
    return LoadedEncoder(
        model_id=model_id,
        module=encoder,
        hidden_size=HIDDEN_SIZE,
        vocab_size=encoder.config.vocab_size,
        pad_token_id=PAD_ID,
        attention="sdpa",
        special_token_ids=frozenset({0, 1, 2, 3}),
        start_token_id=0,
        end_token_id=2,
    )


def test_a_short_cpu_run_reports_the_rows_and_the_rates(tmp_path: Path) -> None:
    benchmark = ThroughputBenchmark(benchmark_settings(tmp_path), models_settings(), CPU, seed=0)
    result = benchmark.run(tiny_loaded())
    assert result.encoder == "org/tiny"
    assert result.steps == 3
    assert result.sequences == 3 * 2 * 3
    assert result.sequences_per_second > 0
    assert result.tokens_per_second > result.sequences_per_second
    assert result.peak_memory_bytes is None
    assert result.device == "cpu"
    assert result.dtype == "float32"
    assert result.attention == "sdpa"


def test_the_run_trains_the_encoder(tmp_path: Path) -> None:
    loaded = tiny_loaded()
    before = loaded.module.embeddings.word_embeddings.weight.detach().clone()
    ThroughputBenchmark(benchmark_settings(tmp_path), models_settings(), CPU, seed=0).run(loaded)
    assert not torch.equal(before, loaded.module.embeddings.word_embeddings.weight.detach())


def test_the_weights_stay_float32_and_the_forward_pass_runs_under_autocast(tmp_path: Path) -> None:
    loaded = tiny_loaded()
    seen: list[bool] = []
    loaded.module.register_forward_hook(
        lambda _module, _inputs, _output: seen.append(torch.is_autocast_enabled("cpu"))
    )
    settings = benchmark_settings(tmp_path, steps=2, warmup_steps=0)
    result = ThroughputBenchmark(settings, models_settings(), CPU, seed=0).run(loaded)
    assert result.dtype == "float32"
    assert result.autocast_dtype == "bfloat16"
    assert result.sequences == 2 * 2 * 3
    assert seen == [True, True]
    assert next(loaded.module.parameters()).dtype == torch.float32


def test_a_pickle_only_encoder_is_converted_then_loaded(tmp_path: Path) -> None:
    encoder = tiny_encoder()
    config = tmp_path / "config"
    encoder.config.save_pretrained(config)
    weights = tmp_path / PICKLE_WEIGHTS_FILE_NAME
    torch.save(encoder.state_dict(), weights)
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    converter = PickleWeightsConverter(
        tmp_path / "converted",
        {"org/pickle": PickleWeightsPin(PINNED, digest)},
        lambda _model, _revision: config,
        lambda _model, _revision, staging: Path(shutil.copy(weights, staging)),
    )
    settings = benchmark_settings(tmp_path)
    spec = EncoderSpec(model="org/pickle", revision=PINNED, attention="sdpa")
    loaded = EncoderLoader(settings, converter).load(spec)
    assert loaded.hidden_size == HIDDEN_SIZE
    assert torch.equal(
        loaded.module.embeddings.word_embeddings.weight, encoder.embeddings.word_embeddings.weight
    )


def test_the_encoder_loader_reads_a_local_safetensors_snapshot(tmp_path: Path) -> None:
    tiny_encoder().save_pretrained(tmp_path, safe_serialization=True)
    loaded = loader(benchmark_settings(tmp_path), tmp_path).load_snapshot(
        tmp_path, "org/tiny", "sdpa"
    )
    assert loaded.hidden_size == HIDDEN_SIZE
    assert loaded.pad_token_id == PAD_ID
    assert loaded.vocab_size == tiny_encoder().config.vocab_size
    assert next(loaded.module.parameters()).dtype == torch.float32


def test_the_runner_refuses_an_encoder_that_params_does_not_list(tmp_path: Path) -> None:
    runner = ThroughputRunner(
        benchmark_settings(tmp_path),
        ThroughputBenchmark(benchmark_settings(tmp_path), models_settings(), CPU, seed=0),
        loader(benchmark_settings(tmp_path), tmp_path),
    )
    with pytest.raises(UnknownEncoderError, match="org/other"):
        runner.run("org/other")


def test_the_runner_refuses_an_encoder_whose_revision_is_the_placeholder(tmp_path: Path) -> None:
    settings = benchmark_settings(tmp_path)
    runner = ThroughputRunner(
        settings,
        ThroughputBenchmark(settings, models_settings(), CPU, seed=0),
        loader(settings, tmp_path),
    )
    with pytest.raises(UnpinnedEncoderError, match="org/unpinned"):
        runner.run("org/unpinned")


def test_the_runner_downloads_runs_and_writes_one_json_file_per_encoder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = tmp_path / "snapshot"
    tiny_encoder().save_pretrained(snapshot, safe_serialization=True)
    requested: list[tuple[str, str]] = []

    def fake_download(model: str, revision: str) -> Path:
        requested.append((model, revision))
        return snapshot

    monkeypatch.setattr("banhammer.models.encoder_loader.download_snapshot", fake_download)
    output = tmp_path / "out"
    settings = benchmark_settings(output)
    runner = ThroughputRunner(
        settings,
        ThroughputBenchmark(settings, models_settings(), CPU, seed=0),
        loader(settings, tmp_path),
    )
    result = runner.run("org/tiny")
    assert requested == [("org/tiny", PINNED)]
    written = ThroughputResult.model_validate_json(
        (output / "throughput_org-tiny.json").read_text()
    )
    assert written == result


def tiny_deberta(directory: Path) -> Path:
    config = DebertaV2Config(
        vocab_size=50,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=64,
        pad_token_id=0,
    )
    DebertaV2Model(config).save_pretrained(directory, safe_serialization=True)
    return directory


def test_deberta_v2_loads_with_eager_attention_and_has_no_sdpa(tmp_path: Path) -> None:
    snapshot = tiny_deberta(tmp_path / "deberta")
    settings = benchmark_settings(tmp_path)
    loaded = loader(settings, tmp_path).load_snapshot(snapshot, "org/deberta", "eager")
    assert loaded.attention == "eager"
    assert loaded.module.config._attn_implementation == "eager"
    with pytest.raises(ValueError, match="scaled_dot_product_attention"):
        loader(settings, tmp_path).load_snapshot(snapshot, "org/deberta", "sdpa")


def test_the_loader_reports_the_special_ids_of_the_configuration(tmp_path: Path) -> None:
    tiny_encoder().save_pretrained(tmp_path / "xlmr", safe_serialization=True)
    loaded = loader(benchmark_settings(tmp_path), tmp_path).load_snapshot(
        tmp_path / "xlmr", "org/tiny", "sdpa"
    )
    assert {PAD_ID, BOS_ID, EOS_ID} <= loaded.special_token_ids
    assert (loaded.start_token_id, loaded.end_token_id) == (BOS_ID, EOS_ID)
