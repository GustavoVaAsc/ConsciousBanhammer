"""The check that a card, its driver and bitsandbytes can run the 4-bit guard."""

import importlib
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from banhammer.models.constants import (
    BYTES_PER_GIB,
    CUDA_CAPABILITY_BASE,
    GPU_PROBE_FEATURES,
    GPU_PROBE_ROWS,
)
from banhammer.models.errors import GuardEnvironmentError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GpuReport:
    """The card that passed the check: its name, compute capability and memory."""

    name: str
    capability: tuple[int, int]
    total_memory_gib: float
    torch_cuda_version: str | None


class GpuCheck:
    """Checks that the card, its driver and bitsandbytes can run the 4-bit guard.

    In order: torch sees a CUDA device, this torch build has kernels for the card, a matrix
    product runs on it and a 4-bit linear layer of bitsandbytes does.

    Every failure is a `GuardEnvironmentError` that says what to change: the usual cause on a
    rented pod is a host driver older than the CUDA of the torch build, so torch sees no device,
    and the fix is another pod, not another command.
    """

    def run(self) -> GpuReport:
        """Run the four checks and return the card.

        Raises:
            GuardEnvironmentError: A check fails.
        """
        if not torch.cuda.is_available():
            message = (
                "torch sees no CUDA device: the pod has no GPU, or its host driver is older than "
                f"the CUDA of this torch build ({torch.version.cuda}); pick a pod whose driver "
                "supports it"
            )
            raise GuardEnvironmentError(message)
        capability = torch.cuda.get_device_capability()
        if not self.arch_supported(capability, torch.cuda.get_arch_list()):
            message = (
                f"this torch build has no kernels for compute capability {capability[0]}."
                f"{capability[1]} (it has {torch.cuda.get_arch_list()})"
            )
            raise GuardEnvironmentError(message)
        self._matrix_product()
        self._four_bit_layer()
        properties = torch.cuda.get_device_properties(torch.cuda.current_device())
        report = GpuReport(
            name=properties.name,
            capability=capability,
            total_memory_gib=properties.total_memory / BYTES_PER_GIB,
            torch_cuda_version=torch.version.cuda,
        )
        logger.info(
            "gpu check passed: %s, capability %d.%d, %.1f GiB, torch CUDA %s",
            report.name,
            capability[0],
            capability[1],
            report.total_memory_gib,
            report.torch_cuda_version,
        )
        return report

    @staticmethod
    def arch_supported(capability: tuple[int, int], arch_list: Sequence[str]) -> bool:
        """Whether a build with `arch_list` runs on a card of `capability`.

        It does when the build holds machine code for the same major generation and an equal or
        lower minor one (binary compatibility within a generation), or PTX of a lower or equal
        version, which the driver compiles when the program starts.
        """
        major, minor = capability
        cubins = [int(match[1]) for item in arch_list if (match := re.fullmatch(r"sm_(\d+)", item))]
        ptx = [
            int(match[1]) for item in arch_list if (match := re.fullmatch(r"compute_(\d+)", item))
        ]
        card = major * CUDA_CAPABILITY_BASE + minor
        return any(
            code // CUDA_CAPABILITY_BASE == major and code <= card for code in cubins
        ) or any(version <= card for version in ptx)

    @staticmethod
    def _matrix_product() -> None:
        try:
            matrix = torch.ones(
                GPU_PROBE_FEATURES, GPU_PROBE_FEATURES, device="cuda", dtype=torch.bfloat16
            )
            product = matrix @ matrix
            torch.cuda.synchronize()
        except RuntimeError as error:
            message = f"a bfloat16 matrix product fails on the card: {error}"
            raise GuardEnvironmentError(message) from error
        if not bool(torch.isfinite(product).all()):
            message = "a bfloat16 matrix product on the card is not finite"
            raise GuardEnvironmentError(message)

    @staticmethod
    def _four_bit_layer() -> None:
        try:
            # D3: gpu extra absent on the Pi
            bnb = importlib.import_module("bitsandbytes")
            layer = bnb.nn.Linear4bit(
                GPU_PROBE_FEATURES,
                GPU_PROBE_FEATURES,
                bias=False,
                compute_dtype=torch.bfloat16,
                quant_type="nf4",
            ).to("cuda")
            output = layer(
                torch.ones(GPU_PROBE_ROWS, GPU_PROBE_FEATURES, device="cuda", dtype=torch.bfloat16)
            )
            torch.cuda.synchronize()
        except (ImportError, OSError, RuntimeError) as error:
            message = (
                "a 4-bit layer of bitsandbytes does not run: its CUDA library does not load or "
                f"does not match the driver or the card ({type(error).__name__}: {error})"
            )
            raise GuardEnvironmentError(message) from error
        if output.shape != (GPU_PROBE_ROWS, GPU_PROBE_FEATURES) or not bool(
            torch.isfinite(output).all()
        ):
            message = "a 4-bit layer of bitsandbytes gives a wrong or non-finite output"
            raise GuardEnvironmentError(message)
