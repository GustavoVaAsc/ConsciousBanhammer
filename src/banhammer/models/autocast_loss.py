"""The loss of a batch with the forward pass under autocast: fp32 master weights, bf16 compute."""

import torch

from banhammer.models.batching import ModelBatch
from banhammer.models.outputs import LossBreakdown
from banhammer.models.trainable_model import TrainableModel


class AutocastedLoss:
    """Runs `model.batch_loss` under `torch.autocast` in the given dtype on the given device.

    The weights stay in the dtype they were built in (float32 master weights), so the gradients
    that reach the optimizer are float32 too; only the forward pass computes in the autocast dtype.
    The loss terms are computed in float32 by the models. The throughput benchmark and the
    trainer share it, so the benchmark times the recipe that trains.
    """

    def __init__(self, device: torch.device, autocast_dtype: torch.dtype) -> None:
        """Take the device type to autocast on and the dtype of the forward pass."""
        self._device_type = device.type
        self._autocast_dtype = autocast_dtype

    def __call__(self, model: TrainableModel, batch: ModelBatch) -> LossBreakdown:
        """The loss of `batch` under `model`, with its gradient graph."""
        with torch.autocast(device_type=self._device_type, dtype=self._autocast_dtype):
            return model.batch_loss(batch)
