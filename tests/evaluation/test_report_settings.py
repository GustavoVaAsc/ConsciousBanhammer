from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.core.settings import ParamsFile
from banhammer.evaluation import EVALUATION_REPORT_SECTION, EvaluationReportSettings

REPO_ROOT = Path(__file__).resolve().parents[2]
SECTION: dict[str, Any] = {
    "output_dir": "data/evaluation",
    "predictions_dir": "data/predictions",
    "sampling_dir": None,
    "models": ["crossencoder", "flat"],
    "comparisons": [{"first": "crossencoder", "second": "flat"}],
}


def test_the_section_of_the_repository_params_file_is_valid() -> None:
    settings = ParamsFile(REPO_ROOT / PARAMS_FILE_NAME).section(
        EVALUATION_REPORT_SECTION, EvaluationReportSettings
    )
    assert settings.models
    assert {name for item in settings.comparisons for name in (item.first, item.second)} <= set(
        settings.models
    )


@pytest.mark.parametrize("key", sorted(SECTION))
def test_a_missing_key_is_rejected_because_there_are_no_defaults(key: str) -> None:
    incomplete = {name: value for name, value in SECTION.items() if name != key}
    with pytest.raises(ValidationError):
        EvaluationReportSettings.model_validate(incomplete)


def test_a_null_sampling_dir_means_an_unweighted_evaluation() -> None:
    assert EvaluationReportSettings.model_validate(SECTION).sampling_dir is None


@pytest.mark.parametrize(
    "update",
    [
        {"models": []},
        {"models": ["a", "a"], "comparisons": []},
        {"models": ["../escape"], "comparisons": []},
        {"models": ["a/../b"], "comparisons": []},
        {"models": ["a/.."], "comparisons": []},
        {"models": [".hidden"], "comparisons": []},
        {"models": ["a/.hidden"], "comparisons": []},
        {"models": ["/absolute/path"], "comparisons": []},
        {"models": ["a/"], "comparisons": []},
        {"models": ["a//b"], "comparisons": []},
        {"models": ["a/b/c"], "comparisons": []},
        {"models": ["a\\b"], "comparisons": []},
        {"models": ["a b"], "comparisons": []},
        {"models": [""], "comparisons": []},
        {"models": ["a", "a/b"], "comparisons": []},
        {"models": ["a/b", "a"], "comparisons": []},
        {"models": ["a/b", "A/B"], "comparisons": []},
        {"comparisons": [{"first": "flat", "second": "flat"}]},
        {"comparisons": [{"first": "flat", "second": "other"}]},
    ],
)
def test_an_invalid_model_list_or_comparison_is_rejected(update: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        EvaluationReportSettings.model_validate(SECTION | update)


@pytest.mark.parametrize(
    "name",
    ["FacebookAI--xlm-roberta-base/rule_conditioned", "Model_1.5", "a/b", "Upper", "v1.2/flat"],
)
def test_a_model_is_a_name_or_a_two_component_relative_path(name: str) -> None:
    settings = EvaluationReportSettings.model_validate(
        SECTION | {"models": [name], "comparisons": []}
    )
    assert settings.models == (name,)


def test_two_models_under_one_encoder_directory_do_not_collide() -> None:
    models = ["enc/rule_conditioned", "enc/flat"]
    settings = EvaluationReportSettings.model_validate(
        SECTION | {"models": models, "comparisons": []}
    )
    assert settings.models == tuple(models)
