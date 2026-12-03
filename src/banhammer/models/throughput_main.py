"""Entry point of the throughput benchmark: `python -m banhammer.models.throughput_main <encoder>`.

Functional module: command-line entry point, not a DVC stage.

Run it by hand on the GPU box once the judge is down (D27). It reads `params.yaml` of the working
directory and benchmarks the encoder named on the command line, which must be listed in
`benchmark.encoders` with a pinned revision.
"""

import argparse
from collections.abc import Sequence

from banhammer.core.pickle_weights import PickleWeightsConverter
from banhammer.core.settings import SeedSettings, StageParams
from banhammer.core.stage_runtime import seed_and_select_device, start_stage
from banhammer.models.encoder_loader import EncoderLoader
from banhammer.models.settings import BenchmarkSettings, ModelsSettings
from banhammer.models.throughput import ThroughputBenchmark
from banhammer.models.throughput_runner import ThroughputRunner


class Params(StageParams):
    """The `params.yaml` sections the benchmark reads."""

    core: SeedSettings
    models: ModelsSettings
    benchmark: BenchmarkSettings


def main(argv: Sequence[str] | None = None) -> None:
    """Benchmark the encoder given as the only argument."""
    parser = argparse.ArgumentParser(description="Throughput benchmark of one encoder (D26).")
    parser.add_argument("encoder", help="a model id listed in benchmark.encoders")
    arguments = parser.parse_args(argv)
    params = start_stage(Params)
    device = seed_and_select_device(params.core)
    converter = PickleWeightsConverter(params.benchmark.converted_dir)
    benchmark = ThroughputBenchmark(params.benchmark, params.models, device, params.core.seed)
    ThroughputRunner(params.benchmark, benchmark, EncoderLoader(params.benchmark, converter)).run(
        arguments.encoder
    )


if __name__ == "__main__":
    main()
