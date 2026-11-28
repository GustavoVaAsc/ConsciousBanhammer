from pathlib import Path

import pytest
from pydantic import ConfigDict

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.core.errors import SettingsDefinitionError, SettingsError
from banhammer.core.settings import SeedSettings, SettingsModel, StageParams


class Tuning(SettingsModel):
    rate: float
    label: str | None


class Training(SettingsModel):
    model_config = ConfigDict(extra="ignore")

    epochs: int
    tuning: Tuning


class TrainParams(StageParams):
    core: SeedSettings
    training: Training


class NotASection(StageParams):
    count: int


DOCUMENT = """\
core:
  seed: 3
  data_dir: data
training:
  epochs: 2
  unrelated: true
  tuning:
    rate: 0.5
    label: null
"""


def write_params(tmp_path: Path, text: str = DOCUMENT) -> Path:
    path = tmp_path / PARAMS_FILE_NAME
    path.write_text(text, encoding="utf-8")
    return path


def test_keys_are_the_dotted_paths_of_every_leaf_of_the_sections() -> None:
    assert TrainParams.read_keys() == {
        "core.seed",
        "training.epochs",
        "training.tuning.rate",
        "training.tuning.label",
    }


def test_load_reads_each_section_and_ignores_keys_a_narrow_section_leaves_out(
    tmp_path: Path,
) -> None:
    params = TrainParams.load(write_params(tmp_path))
    assert params.core.seed == 3
    assert params.training.tuning == Tuning(rate=0.5, label=None)


def test_load_names_the_missing_section(tmp_path: Path) -> None:
    with pytest.raises(SettingsError, match="training"):
        TrainParams.load(write_params(tmp_path, "core:\n  seed: 3\n"))


def test_a_field_that_is_not_a_settings_model_is_rejected() -> None:
    with pytest.raises(SettingsDefinitionError, match="count"):
        NotASection.read_keys()
    with pytest.raises(SettingsDefinitionError, match="count"):
        NotASection.load(Path(PARAMS_FILE_NAME))
