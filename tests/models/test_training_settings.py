from pathlib import Path

import pytest
import torch
import yaml
from pydantic import ValidationError

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.models.settings import BenchmarkSettings, TrainingLocationSettings, TrainingSettings

REPOSITORY = Path(__file__).resolve().parents[2]
PARAMS = yaml.safe_load((REPOSITORY / PARAMS_FILE_NAME).read_text(encoding="utf-8"))


def test_the_repository_params_fill_the_training_settings() -> None:
    settings = TrainingSettings.model_validate(PARAMS["training"])
    assert settings.torch_dtype == torch.float32
    assert settings.torch_autocast_dtype == torch.bfloat16
    assert 0 < settings.validation.ruleset_share < 1
    assert settings.context_dropout == pytest.approx(0.3)


def test_the_location_view_reads_only_the_data_directory_of_the_section() -> None:
    view = TrainingLocationSettings.model_validate(PARAMS["training"])
    assert view.data_dir == TrainingSettings.model_validate(PARAMS["training"]).data_dir
    assert set(TrainingLocationSettings.model_fields) == {"data_dir"}


def test_the_training_and_benchmark_recipes_agree_on_the_precision() -> None:
    training = TrainingSettings.model_validate(PARAMS["training"])
    benchmark = BenchmarkSettings.model_validate(PARAMS["benchmark"])
    assert (training.dtype, training.autocast_dtype) == (benchmark.dtype, benchmark.autocast_dtype)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("dtype", "int4"),
        ("autocast_dtype", "int4"),
        ("learning_rate", 0),
        ("max_epochs", 0),
        ("patience", 0),
        ("accumulation_batches", 0),
        ("context_dropout", 1.0),
        ("max_grad_norm", 0),
        ("min_calibration_rows", 0),
    ],
)
def test_an_out_of_range_value_is_rejected(key: str, value: object) -> None:
    with pytest.raises(ValidationError):
        TrainingSettings.model_validate({**PARAMS["training"], key: value})


@pytest.mark.parametrize("share", [0.0, 1.0])
def test_a_validation_share_must_leave_both_sides_something(share: float) -> None:
    validation = {**PARAMS["training"]["validation"], "ruleset_share": share}
    with pytest.raises(ValidationError):
        TrainingSettings.model_validate({**PARAMS["training"], "validation": validation})


def test_the_calibration_bounds_must_be_ordered_around_one() -> None:
    calibration = {**PARAMS["training"]["calibration"], "min_temperature": 2.0}
    with pytest.raises(ValidationError, match="temperature"):
        TrainingSettings.model_validate({**PARAMS["training"], "calibration": calibration})


def test_an_unknown_key_is_rejected() -> None:
    with pytest.raises(ValidationError):
        TrainingSettings.model_validate({**PARAMS["training"], "epochs": 3})


def test_the_minimum_of_calibration_rows_has_no_default() -> None:
    values = {
        key: value for key, value in PARAMS["training"].items() if key != "min_calibration_rows"
    }
    with pytest.raises(ValidationError, match="min_calibration_rows"):
        TrainingSettings.model_validate(values)
