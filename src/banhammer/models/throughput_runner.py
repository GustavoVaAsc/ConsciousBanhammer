"""Runs the throughput benchmark for one listed encoder and writes its result."""

import logging
from typing import TYPE_CHECKING

from banhammer.core.atomic_write import atomic_destination
from banhammer.models.constants import THROUGHPUT_FILE_TEMPLATE
from banhammer.models.errors import UnknownEncoderError
from banhammer.models.settings import BenchmarkSettings
from banhammer.models.throughput import ThroughputBenchmark, ThroughputResult

if TYPE_CHECKING:
    from banhammer.models.encoder_loader import EncoderLoader

logger = logging.getLogger(__name__)


class ThroughputRunner:
    """Finds an encoder in `benchmark.encoders`, loads it, benchmarks it and saves the result.

    The result is written to `<output_dir>/throughput_<model id with / as ->.json`, one file per
    encoder, so the encoders of the D26 comparison can be run one after another.
    """

    def __init__(
        self, settings: BenchmarkSettings, benchmark: ThroughputBenchmark, loader: "EncoderLoader"
    ) -> None:
        """Take the settings and the two collaborators."""
        self._settings = settings
        self._benchmark = benchmark
        self._loader = loader

    def run(self, model_id: str) -> ThroughputResult:
        """Benchmark the encoder `model_id`.

        Raises:
            UnknownEncoderError: `model_id` is not in `benchmark.encoders`.
            UnpinnedEncoderError: Its revision is still the placeholder.
        """
        spec = next((item for item in self._settings.encoders if item.model == model_id), None)
        if spec is None:
            listed = ", ".join(item.model for item in self._settings.encoders)
            message = f"{model_id} is not in benchmark.encoders ({listed})"
            raise UnknownEncoderError(message)
        result = self._benchmark.run(self._loader.load(spec))
        self._write(result)
        logger.info(
            "%s: %.1f sequences/s, peak memory %s bytes",
            result.encoder,
            result.sequences_per_second,
            result.peak_memory_bytes,
        )
        return result

    def _write(self, result: ThroughputResult) -> None:
        self._settings.output_dir.mkdir(parents=True, exist_ok=True)
        name = THROUGHPUT_FILE_TEMPLATE.format(slug=result.encoder.replace("/", "-"))
        with atomic_destination(self._settings.output_dir / name) as temporary:
            temporary.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
