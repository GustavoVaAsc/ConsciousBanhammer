"""Saving and loading the weights of a model as safetensors, never as a pickle (H16)."""

from pathlib import Path

from safetensors import SafetensorError
from safetensors.torch import load_model, save_model
from torch import nn

from banhammer.core.atomic_write import atomic_destination
from banhammer.models.errors import CheckpointError


class CheckpointStore:
    """Writes a model's parameters (encoder, heads and ordinal cutpoints) to one safetensors file.

    A save replaces the file atomically, so a crash never leaves a half-written checkpoint. A load
    puts the tensors into the parameters of a model of the same architecture, keeping the model's
    own dtype and device. Nothing here unpickles anything.
    """

    def save(self, model: nn.Module, path: Path) -> None:
        """Write the state of `model` to `path`, replacing a file that is there."""
        with atomic_destination(path) as temporary:
            save_model(model, str(temporary))

    def load(self, model: nn.Module, path: Path) -> None:
        """Load the file at `path` into `model`, which must have exactly the saved parameters.

        Raises:
            CheckpointError: The file is missing, is not a valid safetensors file, or does not fit
                the model.
        """
        try:
            load_model(model, str(path), strict=True)
        except FileNotFoundError:
            message = f"{path.name}: the checkpoint cannot be read"
            raise CheckpointError(message) from None
        except SafetensorError:
            message = f"{path.name}: not a valid safetensors file"
            raise CheckpointError(message) from None
        except RuntimeError as error:
            message = f"{path.name}: the checkpoint does not fit the model ({error})"
            raise CheckpointError(message) from error
