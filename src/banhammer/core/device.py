"""Choice of the torch device a stage runs on.

Functional module: one stateless function.
"""

import torch


def select_device() -> torch.device:
    """The CUDA device when there is one, else the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
