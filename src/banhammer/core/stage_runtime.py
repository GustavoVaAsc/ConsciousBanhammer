"""What every DVC stage entry point does first: configure logging, read params, seed, pick a device.

Functional module: stateless start-up helpers of the entry points.
"""

import logging
from pathlib import Path

import torch

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.core.device import select_device
from banhammer.core.seeding import Seeder
from banhammer.core.settings import SeedSettings, StageParams


def start_stage[ParamsT: StageParams](params_type: type[ParamsT]) -> ParamsT:
    """Configure logging and read the sections of `params_type` from the working directory.

    Raises:
        SettingsError: The params file or a section is missing or invalid.
    """
    logging.basicConfig(level=logging.INFO)
    return params_type.load(Path(PARAMS_FILE_NAME))


def seed_and_select_device(settings: SeedSettings) -> torch.device:
    """Seed every random number source from `settings` (H12) and return the device to run on."""
    Seeder(settings.seed).seed_everything()
    return select_device()
