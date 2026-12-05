"""The LoRA adapter of the guard: attaching it to a model, saving it, loading it back (H16)."""

from pathlib import Path
from typing import TYPE_CHECKING

from torch import nn

from banhammer.models.constants import ADAPTER_WEIGHTS_FILE_NAME, LORA_KEY_MARK
from banhammer.models.errors import CheckpointError
from banhammer.models.guard_settings import LoraSettings

if TYPE_CHECKING:
    from peft import PeftModel


def attach_lora(base: nn.Module, lora: LoraSettings) -> "PeftModel":
    """Wrap `base` with a trainable LoRA adapter on the linear layers named in `lora`."""
    # D3: gpu extra absent on the Pi
    from peft import LoraConfig, get_peft_model  # noqa: PLC0415

    config = LoraConfig(
        r=lora.rank,
        lora_alpha=lora.alpha,
        lora_dropout=lora.dropout,
        target_modules=list(lora.target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(base, config)


class AdapterStore:
    """Saves the adapter of a PEFT model to a directory as safetensors and loads it back.

    Only the adapter's tensors are written (never the 4-bit base), with the configuration that
    says how to attach them, so the files are the standard PEFT layout. Nothing is unpickled.
    """

    def __init__(self, directory: Path) -> None:
        """Name the directory; it is created by the first save."""
        self._directory = directory

    @property
    def weights_path(self) -> Path:
        """The safetensors file of the adapter."""
        return self._directory / ADAPTER_WEIGHTS_FILE_NAME

    def save(self, model: nn.Module) -> None:
        """Write the adapter of `model`, replacing the one that is there.

        Raises:
            CheckpointError: `model` is not a PEFT model.
        """
        self._peft_model(model).save_pretrained(str(self._directory), safe_serialization=True)

    def load(self, model: nn.Module) -> None:
        """Load the saved adapter into `model`, which must be a PEFT model of the same shape.

        Raises:
            CheckpointError: `model` is not a PEFT model, or the file is missing or does not fit.
        """
        # D3: gpu extra absent on the Pi
        from peft import set_peft_model_state_dict  # noqa: PLC0415
        from safetensors import SafetensorError  # noqa: PLC0415
        from safetensors.torch import load_file  # noqa: PLC0415

        peft_model = self._peft_model(model)
        try:
            weights = load_file(str(self.weights_path))
        except (FileNotFoundError, SafetensorError):
            message = f"{self._directory.name}: the adapter cannot be read"
            raise CheckpointError(message) from None
        result = set_peft_model_state_dict(peft_model, weights)
        unexpected = getattr(result, "unexpected_keys", [])
        missing = [name for name in getattr(result, "missing_keys", []) if LORA_KEY_MARK in name]
        if unexpected or missing:
            message = (
                f"{self._directory.name}: {len(unexpected)} adapter tensors do not fit and "
                f"{len(missing)} are missing"
            )
            raise CheckpointError(message)

    @staticmethod
    def _peft_model(model: nn.Module) -> "PeftModel":
        # D3: gpu extra absent on the Pi
        from peft import PeftModel  # noqa: PLC0415

        if not isinstance(model, PeftModel):
            message = "the model is not a PEFT model"
            raise CheckpointError(message)
        return model
