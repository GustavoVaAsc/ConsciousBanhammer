import json
from pathlib import Path

import polars as pl
import pytest
import torch

from banhammer.evaluation import parse_frame
from banhammer.models.fold_artifacts import FoldArtifacts
from banhammer.models.guard_input_builder import GuardInputBuilder
from banhammer.models.guard_probe import GuardProbe
from guard_tiny import llama_tokenizer, tiny_llama
from models_guard import run_settings, synthetic_data, vocabulary

pytest.importorskip("peft")

from banhammer.models.guard_adapter import attach_lora

CPU = torch.device("cpu")


def probe(**changes: object) -> GuardProbe:
    run = run_settings(
        benchmark_steps=3, benchmark_scoring_batches=2, smoke_steps=2, smoke_pairs=6, **changes
    )
    return GuardProbe(
        run,
        GuardInputBuilder(llama_tokenizer(), vocabulary(), 700, run.guard.context_max_tokens),
        lambda: attach_lora(tiny_llama(), run.guard.lora),
        CPU,
    )


def test_the_benchmark_times_checkpointing_on_and_off_and_estimates_the_fold() -> None:
    report = probe().benchmark(synthetic_data(), 1, price_per_hour=0.89)
    assert [item.gradient_checkpointing for item in report.training] == [True, False]
    for item in report.training:
        assert not item.out_of_memory
        assert item.sequences_per_second and item.tokens_per_second
        assert item.peak_memory_gib is None
    assert report.scoring.sequences_per_second > 0
    assert report.estimated_fold_hours == pytest.approx(
        report.estimated_training_hours + report.estimated_scoring_hours
    )
    assert report.estimated_fold_cost == pytest.approx(report.estimated_fold_hours * 0.89)
    assert report.exceeds_max_hours is False
    assert report.n_train > 0


def test_the_benchmark_gives_no_cost_without_a_price() -> None:
    report = probe().benchmark(synthetic_data(), 1, price_per_hour=None)
    assert report.price_per_hour is None
    assert report.estimated_fold_cost is None


def test_the_smoke_run_trains_scores_round_trips_the_adapter_and_writes_a_valid_frame(
    tmp_path: Path,
) -> None:
    artifacts = FoldArtifacts(tmp_path, 1)
    report = probe().smoke(synthetic_data(), 1, artifacts)
    assert report.steps == 2
    assert report.test_rows == 6
    assert report.adapter_round_trip
    frame = pl.read_parquet(artifacts.directory / "predictions.parquet")
    assert parse_frame(frame).size == 6
    json.dumps(report.model_dump())
