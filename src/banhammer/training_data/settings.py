"""The `training_data` section of `params.yaml`: how much of the pool may go unlabelled."""

from pydantic import Field

from banhammer.core.settings import SettingsModel


class TrainingDataSettings(SettingsModel):
    """The `training_data` section: the tolerance of the build for pairs the lead did not label.

    `max_unlabelled_fraction` is the largest share of the pairs of the pool (those the minors
    guard did not flag) that may be left out because the lead model refused or failed them and
    the owner gave no label. Above it the build stops, since a model trained on what is left
    would be trained on a biased subset. A pair with no row in the Step-B labels at all stops the
    build whatever the share, because it means the labelling was partial.
    """

    max_unlabelled_fraction: float = Field(ge=0, le=1)
