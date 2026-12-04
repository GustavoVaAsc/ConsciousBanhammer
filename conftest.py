"""Root pytest configuration: registers the `gpu` and `integration` markers."""

import os

import pytest

from gpu_selection import excludes_gpu_tests

PARALLEL_THREADS = "1"
GPU_GROUP = "gpu"


def pytest_configure(config: pytest.Config) -> None:
    """Register the markers; a unit run stays off the GPU, one thread per parallel worker."""
    config.addinivalue_line("markers", "gpu: needs a CUDA device; run on the GPU box only")
    config.addinivalue_line(
        "markers", "integration: calls real backends and may spend API budget; run only on request"
    )
    if excludes_gpu_tests(config.getoption("markexpr", default="")):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if config.getoption("numprocesses", default=0):
        os.environ.setdefault("OMP_NUM_THREADS", PARALLEL_THREADS)
        os.environ.setdefault("MKL_NUM_THREADS", PARALLEL_THREADS)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Put every `gpu` test in one xdist group, so they share a worker and one CUDA context."""
    for item in items:
        if item.get_closest_marker("gpu"):
            item.add_marker(pytest.mark.xdist_group(GPU_GROUP))
