import logging
from pathlib import Path

import pytest
import torch

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.core.settings import SeedSettings, StageParams
from banhammer.core.stage_runtime import seed_and_select_device, start_stage


class SeedParams(StageParams):
    core: SeedSettings


def test_start_stage_reads_the_params_of_the_working_directory_and_sets_up_logging(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / PARAMS_FILE_NAME).write_text("core:\n  seed: 5\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    configured: list[int] = []
    monkeypatch.setattr(logging, "basicConfig", lambda *, level: configured.append(level))
    assert start_stage(SeedParams).core.seed == 5
    assert configured == [logging.INFO]


def test_the_device_is_returned_after_the_generators_are_seeded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    device = seed_and_select_device(SeedSettings(seed=11))
    first = torch.rand(1)
    seed_and_select_device(SeedSettings(seed=11))
    assert device == torch.device("cpu")
    assert torch.equal(torch.rand(1), first)
