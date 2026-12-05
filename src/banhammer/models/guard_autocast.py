"""The autocast context of the guard's forward passes.

Functional module: one stateless helper shared by training and scoring.
"""

import torch


def guard_autocast(device: torch.device, dtype: torch.dtype) -> torch.autocast:
    """Autocast to `dtype` on `device`; `float32` means no autocast, as in a CPU test."""
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype != torch.float32)
