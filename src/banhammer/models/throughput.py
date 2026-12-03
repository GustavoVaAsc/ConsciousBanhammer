"""The throughput benchmark: a fixed number of training steps on synthetic inputs (D25, D26)."""

import time
from dataclasses import dataclass

import torch
from pydantic import Field

from banhammer.core.seeding import Seeder
from banhammer.models.batching import ModelBatch, PaddingCollator
from banhammer.models.classifier import RuleConditionedClassifier
from banhammer.models.constants import SYNTHETIC_STREAM
from banhammer.models.loaded_encoder import LoadedEncoder
from banhammer.models.records import ModelsRecord
from banhammer.models.settings import BenchmarkSettings, ModelsSettings
from banhammer.models.synthetic_messages import SyntheticMessages, TokenSpace


class ThroughputResult(ModelsRecord):
    """What one benchmark run measured, with the settings it ran under.

    `sequences` and `tokens` count what the timed steps pushed through the encoder: rows and
    non-padding tokens. `peak_memory_bytes` is the peak CUDA allocation, absent on the CPU.
    """

    encoder: str
    device: str
    dtype: str
    autocast_dtype: str
    attention: str
    steps: int = Field(gt=0)
    warmup_steps: int = Field(ge=0)
    sequences: int = Field(gt=0)
    tokens: int = Field(gt=0)
    seconds: float = Field(gt=0)
    sequences_per_second: float = Field(gt=0)
    tokens_per_second: float = Field(gt=0)
    peak_memory_bytes: int | None


@dataclass(frozen=True)
class _Timing:
    sequences: int
    tokens: int
    seconds: float


class ThroughputBenchmark:
    """Trains a `RuleConditionedClassifier` for a fixed number of steps and times it.

    The inputs are synthetic, drawn with the length distribution of `benchmark.lengths`, so the
    run needs no data and no tokenizer. Batches are built before the clock starts, so the timing
    covers the forward pass, the backward pass and the optimizer step. The first `warmup_steps`
    are run and left out of the timing. On CUDA the peak memory is measured from the model's
    creation. The recipe is fp32 master weights (`benchmark.dtype`) with the forward pass under
    autocast in `benchmark.autocast_dtype` (bf16).
    Run it by hand on the GPU box once the judge is down (D27), never in a test.
    """

    def __init__(
        self,
        settings: BenchmarkSettings,
        models: ModelsSettings,
        device: torch.device,
        seed: int,
    ) -> None:
        """Take the benchmark and model settings, the device to run on and the seed."""
        self._settings = settings
        self._models = models
        self._device = device
        self._seeder = Seeder(seed)

    def run(self, encoder: LoadedEncoder) -> ThroughputResult:
        """Train `encoder` for `steps` timed steps (after the warm-up) and report the rates."""
        self._seeder.seed_everything()
        batches = self._batches(encoder)
        if self._device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self._device)
        model = RuleConditionedClassifier(
            encoder.module,
            encoder.hidden_size,
            self._models,
            self._device,
            self._settings.torch_dtype,
        ).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=self._settings.learning_rate)
        timing = self._timed_steps(model, optimizer, batches)
        return ThroughputResult(
            encoder=encoder.model_id,
            device=str(self._device),
            dtype=self._settings.dtype,
            autocast_dtype=self._settings.autocast_dtype,
            attention=encoder.attention,
            steps=self._settings.steps,
            warmup_steps=self._settings.warmup_steps,
            sequences=timing.sequences,
            tokens=timing.tokens,
            seconds=timing.seconds,
            sequences_per_second=timing.sequences / timing.seconds,
            tokens_per_second=timing.tokens / timing.seconds,
            peak_memory_bytes=self._peak_memory(),
        )

    def _batches(self, encoder: LoadedEncoder) -> list[ModelBatch]:
        synthetic = SyntheticMessages(
            self._settings,
            TokenSpace(
                vocab_size=encoder.vocab_size,
                special_ids=encoder.special_token_ids,
                start_id=encoder.start_token_id,
                end_id=encoder.end_token_id,
            ),
            self._models.layout.max_length,
            self._seeder.numpy_generator(SYNTHETIC_STREAM),
        )
        collator = PaddingCollator(encoder.pad_token_id)
        return [
            collator.collate(
                synthetic.draw(self._settings.messages_per_step, self._settings.items_per_message)
            ).to(self._device)
            for _ in range(self._settings.warmup_steps + self._settings.steps)
        ]

    def _timed_steps(
        self,
        model: RuleConditionedClassifier,
        optimizer: torch.optim.Optimizer,
        batches: list[ModelBatch],
    ) -> _Timing:
        warmup = self._settings.warmup_steps
        for batch in batches[:warmup]:
            self._step(model, optimizer, batch)
        self._synchronize()
        start = time.perf_counter()
        for batch in batches[warmup:]:
            self._step(model, optimizer, batch)
        self._synchronize()
        seconds = time.perf_counter() - start
        timed = batches[warmup:]
        return _Timing(
            sequences=sum(batch.input_ids.shape[0] for batch in timed),
            tokens=sum(int(batch.attention_mask.sum()) for batch in timed),
            seconds=seconds,
        )

    def _step(
        self,
        model: RuleConditionedClassifier,
        optimizer: torch.optim.Optimizer,
        batch: ModelBatch,
    ) -> None:
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=self._device.type, dtype=self._settings.torch_autocast_dtype
        ):
            total = model.loss(model(batch), batch).total
        torch.autograd.backward(total)
        optimizer.step()

    def _synchronize(self) -> None:
        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)

    def _peak_memory(self) -> int | None:
        if self._device.type != "cuda":
            return None
        return int(torch.cuda.max_memory_allocated(self._device))
