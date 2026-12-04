"""The `evaluation_report` section of `params.yaml`: the models to evaluate and the file places."""

from itertools import combinations
from pathlib import Path
from typing import Annotated, Self

from pydantic import Field, StringConstraints, model_validator

from banhammer.core.settings import SettingsModel
from banhammer.evaluation.constants import MODEL_PATH_PATTERN

type ModelName = Annotated[str, StringConstraints(pattern=MODEL_PATH_PATTERN)]


def _collide(first: str, second: str) -> bool:
    """Whether two model paths are one directory, or one lies inside the other.

    The comparison ignores case, because a case-insensitive file system makes `A/B` and `a/b` one
    directory.
    """
    low, other = first.casefold(), second.casefold()
    return low == other or low.startswith(f"{other}/") or other.startswith(f"{low}/")


class ComparisonSettings(SettingsModel):
    """Two models whose paired difference (`first` minus `second`) the report gives."""

    first: ModelName
    second: ModelName


class EvaluationReportSettings(SettingsModel):
    """Tunables of the `evaluation_report` stage.

    `predictions_dir` holds the directory of each model, named as in `models`, and each holds the
    test-set predictions of every outer fold as `fold_<k>/predictions.parquet`, in the frame
    `parse_frame` reads. A model is a relative path of one or two components, as S5 writes it
    (`<encoder slug>/<kind>`): each component is letters, digits, `.`, `_` and `-`, does not start
    with a dot, and the models neither repeat nor contain one another.

    `sampling_dir` holds the sampling table of D44 (`pair_sampling.parquet`); null means
    that every pair weighs 1 and the report has no source slice. The report and the DVCLive
    metrics are written to `output_dir`. The generator of the bootstrap is the `core.seed` stream
    of the report, so the intervals are the same on a rerun.
    """

    output_dir: Path
    predictions_dir: Path
    sampling_dir: Path | None
    models: tuple[ModelName, ...] = Field(min_length=1)
    comparisons: tuple[ComparisonSettings, ...]

    @model_validator(mode="after")
    def models_are_distinct_and_comparisons_name_them(self) -> Self:
        """No two models share a directory, and each comparison names two of them, once each."""
        if any(_collide(first, second) for first, second in combinations(self.models, 2)):
            message = "two models in `models` are one directory or one lies inside the other"
            raise ValueError(message)
        for comparison in self.comparisons:
            named = {comparison.first, comparison.second}
            if comparison.first == comparison.second or not named <= set(self.models):
                message = (
                    f"comparison '{comparison.first}' against '{comparison.second}' is invalid"
                )
                raise ValueError(message)
        return self
