"""Entry point of the training of one outer fold: `python -m banhammer.models.fold_main <encoder>`.

Functional module: command-line entry point, not a DVC stage (no stage can depend on labels that do
not exist yet; `src/banhammer/models/README.md` has the `dvc.yaml` entry to add when they do).

    uv run python -m banhammer.models.fold_main FacebookAI/xlm-roberta-base --fold 1

It reads `params.yaml` of the working directory, the training examples of `training.data_dir`
(`TrainingDataStore`), the encoder named on the command line, which must be listed in
`benchmark.encoders` with a pinned revision, and trains, calibrates and predicts fold `k`. The
outputs go to `<training.output_dir>/<encoder slug>/<kind>/fold_<k>/`; with `--all-data` instead of
`--fold` they go to `.../all/` (see `FoldRunner.run_all_data`). Do not run it
while the judge holds the GPU (D27).
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

from banhammer.core.pickle_weights import PickleWeightsConverter
from banhammer.core.settings import SeedSettings, StageParams
from banhammer.core.stage_runtime import seed_and_select_device, start_stage
from banhammer.core.text import clip, clip_all
from banhammer.models.all_data_report import AllDataProvenance, AllDataReport
from banhammer.models.constants import CROSS_ENCODER_FORMAT_VERSION, ModelKind
from banhammer.models.encoder_loader import EncoderLoader
from banhammer.models.encoder_slug import encoder_slugs
from banhammer.models.errors import UnknownEncoderError
from banhammer.models.fold_runner import FoldReport, FoldRunner, RunSettings
from banhammer.models.input_builder import InputBuilder
from banhammer.models.loaded_encoder import LoadedEncoder
from banhammer.models.run_record import EnvironmentCollector, RunRecord
from banhammer.models.settings import BenchmarkSettings, ModelsSettings, TrainingSettings
from banhammer.models.training_store import TrainingDataStore


class Params(StageParams):
    """The `params.yaml` sections the fold training reads."""

    core: SeedSettings
    models: ModelsSettings
    benchmark: BenchmarkSettings
    training: TrainingSettings


def main(argv: Sequence[str] | None = None) -> FoldReport | AllDataReport:
    """Train the fold given on the command line, or all the data, and return the report.

    `--fold k` trains, calibrates and predicts fold `k`. `--all-data` trains the final model on
    every unique pair of the data, calibrates it and writes no predictions: it has no test set
    and is not evaluated (its quality is the cross-validated estimate of the folds). The two are
    exclusive.

    Raises:
        UnknownEncoderError: The encoder is not in `benchmark.encoders`.
        InvalidEncoderIdError: A listed model id cannot name a directory.
        EncoderSlugCollisionError: Two listed encoders would share an output directory.
    """
    arguments = _parser().parse_args(argv)
    params = start_stage(Params)
    spec = next(
        (item for item in params.benchmark.encoders if item.model == arguments.encoder), None
    )
    if spec is None:
        listed = clip_all(item.model for item in params.benchmark.encoders)
        message = f"{clip(arguments.encoder)} is not in benchmark.encoders ({listed})"
        raise UnknownEncoderError(message)
    slug = encoder_slugs(item.model for item in params.benchmark.encoders)[spec.model]
    device = seed_and_select_device(params.core)
    loader = EncoderLoader(params.benchmark, PickleWeightsConverter(params.benchmark.converted_dir))
    snapshot = loader.snapshot(spec)

    def fresh_encoder() -> LoadedEncoder:
        return loader.load_snapshot(snapshot, spec.model, spec.attention)

    data, digest = TrainingDataStore().read_with_digest(params.training.data_dir)
    record = RunRecord(
        environment=EnvironmentCollector(Path()).collect(
            spec.model, spec.revision, digest, params.core.seed
        ),
        price_per_hour=arguments.price_per_hour,
    )
    runner = FoldRunner(
        RunSettings(
            training=params.training, models=params.models, seed=params.core.seed, record=record
        ),
        InputBuilder(loader.load_tokenizer(snapshot), params.models.layout),
        fresh_encoder,
        device,
        arguments.kind,
    )
    output_dir = params.training.output_dir / slug / arguments.kind.value
    if arguments.all_data:
        provenance = AllDataProvenance(
            kind=arguments.kind.value,
            base_model=spec.model,
            base_revision=spec.revision,
            format_version=CROSS_ENCODER_FORMAT_VERSION,
            training_data=digest,
            seed=params.core.seed,
        )
        return runner.run_all_data(data, output_dir, provenance)
    return runner.run(data, arguments.fold, output_dir)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train one outer fold with one encoder (D42).")
    parser.add_argument("encoder", help="a model id listed in benchmark.encoders")
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--fold", type=int)
    scope.add_argument("--all-data", action="store_true", help="train on every unique pair")
    parser.add_argument(
        "--kind", type=ModelKind, choices=list(ModelKind), default=ModelKind.RULE_CONDITIONED
    )
    parser.add_argument(
        "--price-per-hour", type=float, default=None, help="USD per hour, for the cost in timing"
    )
    return parser


if __name__ == "__main__":
    main()
