"""Entry point of the Llama Guard baseline: `python -m banhammer.models.llama_guard_main`.

Functional module: command-line entry point, not a DVC stage (the model is gated, trained on a
rented GPU by hand and its outputs are copied back; `src/banhammer/models/README.md`, "The Llama
Guard baseline", has the runbook).

    uv run python -m banhammer.models.llama_guard_main --fold 1 --price-per-hour 0.89

One mode per call. `--check-gpu` runs the checks of a card, its driver and bitsandbytes and
nothing else. `--download` fetches the pinned snapshot, which needs no GPU. `--benchmark` times a
few real steps with gradient checkpointing on and off and prints the estimated time and cost of
a fold; `--smoke` runs a handful of steps and scores 20 pairs, on any card that holds the model.
Without a mode, `--fold k [k ...]` fine-tunes, calibrates and predicts those folds, one after the
other, to `<llama_guard.output_dir>/llama-guard/qlora/fold_<k>/`; `--all-data` instead trains the
final model on every unique pair, with no test set and no predictions, to `.../qlora/all/`.
Every mode but `--download` checks the GPU first, before reading the model.

The wall-clock limit `llama_guard.max_hours` covers the process: training stops
`scoring_reserve_hours` before it, the fold is still calibrated, scored and written, and the
process then ends with `WallClockLimitError` (a non-zero exit). Run one fold per process on a pod
that bills by the hour. `--price-per-hour` has no default: without it no cost is printed.
"""

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import torch

from banhammer.core.atomic_write import atomic_destination
from banhammer.core.device import select_device
from banhammer.core.model_snapshot import download_snapshot
from banhammer.core.settings import SeedSettings, StageParams
from banhammer.core.stage_runtime import start_stage
from banhammer.models.all_data_report import AllDataProvenance
from banhammer.models.constants import (
    GUARD_BENCHMARK_DIRECTORY,
    GUARD_BENCHMARK_FILE_NAME,
    GUARD_FORMAT_VERSION,
    GUARD_KIND,
    GUARD_MODEL_SLUG,
    GUARD_SMOKE_KIND,
    SECONDS_PER_HOUR,
    SMOKE_REPORT_FILE_NAME,
)
from banhammer.models.encoder_loader import EncoderLoader
from banhammer.models.errors import UnpinnedEncoderError, WallClockLimitError
from banhammer.models.fold_artifacts import FoldArtifacts
from banhammer.models.guard_fold_runner import GuardFoldReport, GuardFoldRunner
from banhammer.models.guard_gpu_check import GpuCheck
from banhammer.models.guard_input_builder import GuardInputBuilder
from banhammer.models.guard_model import GuardModelFactory
from banhammer.models.guard_parts import GuardRunSettings
from banhammer.models.guard_probe import GuardProbe
from banhammer.models.guard_settings import LlamaGuardSettings, TrainingSplitSettings
from banhammer.models.guard_vocabulary import GuardVocabulary
from banhammer.models.records import ModelsRecord
from banhammer.models.run_record import EnvironmentCollector, RunRecord, RunRecorder
from banhammer.models.settings import BatchingSettings
from banhammer.models.training_records import TrainingData
from banhammer.models.training_store import TrainingDataStore
from banhammer.models.wall_clock import WallClock

logger = logging.getLogger(__name__)


class Params(StageParams):
    """The `params.yaml` sections the guard reads."""

    core: SeedSettings
    training: TrainingSplitSettings
    llama_guard: LlamaGuardSettings


def main(argv: Sequence[str] | None = None) -> list[GuardFoldReport]:
    """Run the mode given on the command line; the reports of the folds it ran, else none.

    Raises:
        GuardEnvironmentError: The GPU, its driver or bitsandbytes cannot run the 4-bit guard.
        UnpinnedEncoderError: The revision of `llama_guard.model` is the placeholder.
        WallClockLimitError: The wall-clock limit ended training, or left no time for a run.
    """
    arguments = _arguments(argv)
    params = start_stage(Params)
    guard = params.llama_guard
    clock = WallClock.from_settings(guard)
    if arguments.check_gpu:
        GpuCheck().run()
        return []
    _require_pinned(guard)
    if arguments.download:
        _snapshot(guard)
        return []
    GpuCheck().run()
    snapshot = _snapshot(guard)
    data, digest = TrainingDataStore().read_with_digest(params.training.data_dir)
    tokenizer = EncoderLoader.load_tokenizer(snapshot)
    vocabulary = GuardVocabulary.read(tokenizer, max(len(item.rules) for item in data.rulesets))
    builder = GuardInputBuilder(tokenizer, vocabulary, guard.max_length, guard.context_max_tokens)
    factory = GuardModelFactory(guard, snapshot)
    device = select_device()
    base = guard.output_dir / GUARD_MODEL_SLUG
    record = RunRecord(
        environment=EnvironmentCollector(Path()).collect(
            guard.model.model, guard.model.revision, digest, params.core.seed
        ),
        price_per_hour=arguments.price_per_hour,
        startup_seconds=clock.elapsed_seconds,
    )
    if arguments.benchmark or arguments.smoke:
        return _probe(arguments, params, (builder, factory, device), (data, base, record))
    run = GuardRunSettings(guard, params.training, params.core.seed, record)
    runner = GuardFoldRunner(run, builder, factory, device, clock)
    if arguments.all_data:
        provenance = AllDataProvenance(
            kind=GUARD_KIND,
            base_model=guard.model.model,
            base_revision=guard.model.revision,
            format_version=GUARD_FORMAT_VERSION,
            training_data=digest,
            seed=params.core.seed,
        )
        reports: list[GuardFoldReport] = []
        timed_out = runner.run_all_data(data, base / GUARD_KIND, provenance).outcome.timed_out
    else:
        reports = [runner.run(data, fold, base / GUARD_KIND) for fold in arguments.fold]
        timed_out = any(report.outcome.timed_out for report in reports)
    _print_cost(clock, arguments.price_per_hour)
    if timed_out:
        message = (
            f"llama_guard.max_hours ({guard.max_hours} h) ended training early: the run was "
            "scored and written with the adapter of the best epoch reached"
        )
        raise WallClockLimitError(message)
    return reports


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = _parser()
    arguments = parser.parse_args(argv)
    modes = [arguments.check_gpu, arguments.download, arguments.benchmark, arguments.smoke]
    if sum(modes) > 1 or (not any(modes) and not (arguments.fold or arguments.all_data)):
        parser.error("choose one mode, or --fold / --all-data alone")
    if (arguments.benchmark or arguments.smoke) and not arguments.fold:
        parser.error("--benchmark and --smoke need --fold")
    if arguments.all_data and any(modes):
        parser.error("--all-data is a run of its own: it takes no other mode")
    return arguments


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="The fine-tuned Llama Guard 3 baseline (QLoRA).")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--fold", type=int, nargs="+", help="the outer fold(s) to run, from 1")
    scope.add_argument(
        "--all-data", action="store_true", help="train the final model on every unique pair"
    )
    parser.add_argument("--check-gpu", action="store_true", help="check the card and exit")
    parser.add_argument("--download", action="store_true", help="fetch the pinned snapshot, exit")
    parser.add_argument("--benchmark", action="store_true", help="time a few steps of --fold")
    parser.add_argument("--smoke", action="store_true", help="a few steps and 20 pairs of --fold")
    parser.add_argument(
        "--price-per-hour", type=float, default=None, help="USD per hour of the pod, for the cost"
    )
    return parser


def _require_pinned(guard: LlamaGuardSettings) -> None:
    if not guard.model.is_pinned:
        message = f"{guard.model.model} has no pinned revision in params.yaml yet"
        raise UnpinnedEncoderError(message)


def _snapshot(guard: LlamaGuardSettings) -> Path:
    return download_snapshot(guard.model.model, guard.model.revision)


def _probe(
    arguments: argparse.Namespace,
    params: Params,
    parts: tuple[GuardInputBuilder, GuardModelFactory, torch.device],
    where: tuple[TrainingData, Path, RunRecord],
) -> list[GuardFoldReport]:
    builder, factory, device = parts
    data, base, record = where
    guard = params.llama_guard
    fold = arguments.fold[0]
    if arguments.smoke:
        rows = guard.smoke_max_rows
        guard = guard.model_copy(
            update={
                "batching": BatchingSettings(
                    max_rows=rows, chunk_factor=guard.batching.chunk_factor
                ),
                "eval_max_rows": rows,
            }
        )
    probe = GuardProbe(
        GuardRunSettings(guard, params.training, params.core.seed, record), builder, factory, device
    )
    if arguments.smoke:
        artifacts = FoldArtifacts(base / GUARD_SMOKE_KIND, fold)
        artifacts.prepare()
        with RunRecorder(artifacts.directory, record):
            report: ModelsRecord = probe.smoke(data, fold, artifacts)
        artifacts.write_report(report)
        _write(base / GUARD_SMOKE_KIND / SMOKE_REPORT_FILE_NAME, report)
    else:
        directory = base / GUARD_BENCHMARK_DIRECTORY
        directory.mkdir(parents=True, exist_ok=True)
        with RunRecorder(directory, record):
            report = probe.benchmark(data, fold, arguments.price_per_hour)
        _write(directory / GUARD_BENCHMARK_FILE_NAME, report)
    logger.info("%s", report.model_dump_json())
    return []


def _write(path: Path, record: ModelsRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_destination(path) as temporary:
        temporary.write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")


def _print_cost(clock: WallClock, price_per_hour: float | None) -> None:
    hours = clock.elapsed_seconds / SECONDS_PER_HOUR
    if price_per_hour is None:
        logger.info("elapsed %.2f h (no --price-per-hour, so no cost estimate)", hours)
    else:
        logger.info(
            "elapsed %.2f h; estimated cost $%.2f at $%.2f per hour",
            hours,
            hours * price_per_hour,
            price_per_hour,
        )


if __name__ == "__main__":
    main()
