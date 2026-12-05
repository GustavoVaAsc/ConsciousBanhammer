"""S5 input: the training data built from the pairs with folds, the sampling and the labels.

`training_data` imports `core`, `models` (the `TrainingData` contract), `rules`, and through
their public exports `pairing`, `labeling` and `messages`.
"""

from banhammer.training_data.builder import BuildInputs, TrainingDataBuild, TrainingDataBuilder
from banhammer.training_data.constants import (
    TRAINING_DATA_REPORT_FILE_NAME,
    TRAINING_DATA_SECTION,
    LabelOrigin,
    LeftOutReason,
)
from banhammer.training_data.errors import TrainingDataBuildError
from banhammer.training_data.label_resolver import PairLabelResolver, ResolvedLabels
from banhammer.training_data.records import ExtraExample, LeftOutCount, TrainingDataReport
from banhammer.training_data.settings import TrainingDataSettings
from banhammer.training_data.sources import SourceLocations, TrainingDataSources
from banhammer.training_data.stage import TrainingDataStage
from banhammer.training_data.synthetic_extras import extras_of

__all__ = [
    "TRAINING_DATA_REPORT_FILE_NAME",
    "TRAINING_DATA_SECTION",
    "BuildInputs",
    "ExtraExample",
    "LabelOrigin",
    "LeftOutCount",
    "LeftOutReason",
    "PairLabelResolver",
    "ResolvedLabels",
    "SourceLocations",
    "TrainingDataBuild",
    "TrainingDataBuildError",
    "TrainingDataBuilder",
    "TrainingDataReport",
    "TrainingDataSettings",
    "TrainingDataSources",
    "TrainingDataStage",
    "extras_of",
]
