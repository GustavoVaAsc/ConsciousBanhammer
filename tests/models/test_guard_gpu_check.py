import pytest
import torch

from banhammer.models.errors import GuardEnvironmentError
from banhammer.models.guard_gpu_check import GpuCheck

BLACKWELL = (12, 0)
ADA = (8, 9)


def test_a_card_with_its_own_machine_code_is_supported() -> None:
    assert GpuCheck.arch_supported(BLACKWELL, ["sm_80", "sm_90", "sm_120"])


def test_a_card_is_supported_by_machine_code_of_a_lower_minor_of_its_generation() -> None:
    assert GpuCheck.arch_supported(ADA, ["sm_80", "sm_86"])


def test_a_card_is_supported_by_ptx_of_an_older_version_it_can_compile() -> None:
    assert GpuCheck.arch_supported(BLACKWELL, ["sm_80", "compute_90"])


def test_a_new_card_is_not_supported_by_a_build_of_older_generations_only() -> None:
    assert not GpuCheck.arch_supported(BLACKWELL, ["sm_80", "sm_86", "sm_90"])
    assert not GpuCheck.arch_supported(BLACKWELL, ["sm_90a"])


@pytest.mark.skipif(torch.cuda.is_available(), reason="the host has a usable CUDA device")
def test_a_host_without_cuda_fails_fast_with_what_to_change() -> None:
    with pytest.raises(GuardEnvironmentError, match="driver"):
        GpuCheck().run()
