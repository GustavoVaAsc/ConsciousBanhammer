"""Loading Llama Guard 3 in 4 bits from a pinned snapshot and giving it a LoRA adapter (QLoRA)."""

import importlib
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

from banhammer.core.model_snapshot import verify_snapshot
from banhammer.models.constants import CHECKPOINTING_KWARGS, TORCH_DTYPES
from banhammer.models.guard_adapter import attach_lora
from banhammer.models.guard_settings import LlamaGuardSettings


def set_gradient_checkpointing(model: nn.Module, *, enabled: bool) -> None:
    """Turn the recomputation of activations in the backward pass on or off on a loaded model."""
    if enabled:
        model.activation_checkpointing_enable(  # type: ignore[operator]
            activation_checkpointing_kwargs=dict(CHECKPOINTING_KWARGS)
        )
    else:
        model.activation_checkpointing_disable()  # type: ignore[operator]


class GuardModelFactory:
    """Builds a fresh 4-bit base model with a trainable LoRA adapter, every time it is called.

    The base is read from the local snapshot of the pinned commit, safetensors only and without
    remote code (H16), quantized to 4 bits as it loads (`quantization`), prepared for training
    on a quantized base (`prepare_model_for_kbit_training`: the norms and the embeddings in
    float32, the activations checkpointed when `training.gradient_checkpointing` asks), and
    wrapped by `attach_lora`. It needs a CUDA device and the `gpu` extra.
    """

    def __init__(self, settings: LlamaGuardSettings, snapshot: Path) -> None:
        """Take the settings and the directory of the model snapshot."""
        self._settings = settings
        self._snapshot = snapshot

    def __call__(self) -> nn.Module:
        """The prepared model, on the current CUDA device."""
        # D3: gpu extra absent on the Pi
        peft = importlib.import_module("peft")
        base = peft.prepare_model_for_kbit_training(
            self._load_base(),
            use_gradient_checkpointing=self._settings.training.gradient_checkpointing,
            gradient_checkpointing_kwargs=dict(CHECKPOINTING_KWARGS),
        )
        return attach_lora(base, self._settings.lora)

    def _load_base(self) -> nn.Module:
        verify_snapshot(self._snapshot)
        quantization = self._settings.quantization
        dtype = TORCH_DTYPES[quantization.compute_dtype]
        return AutoModelForCausalLM.from_pretrained(
            self._snapshot,
            quantization_config=BitsAndBytesConfig(  # type: ignore[no-untyped-call]
                load_in_4bit=True,
                bnb_4bit_quant_type=quantization.quant_type,
                bnb_4bit_use_double_quant=quantization.double_quant,
                bnb_4bit_compute_dtype=dtype,
            ),
            dtype=dtype,
            attn_implementation=self._settings.model.attention,
            trust_remote_code=False,
            local_files_only=True,
            use_safetensors=True,
            device_map={"": torch.cuda.current_device()},
        )
