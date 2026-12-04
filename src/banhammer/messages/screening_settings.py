"""The `screening` section of `params.yaml` (D44): how many processes screen the texts."""

from pydantic import Field

from banhammer.core.settings import SettingsModel


class ScreeningSettings(SettingsModel):
    """The processes that run the minors guard and the pattern signals over a stage's texts.

    `workers` is the size of the process pool: 0 or 1 screens in the calling process. The count
    changes the speed and never the flags or the scores, so it is not part of the mining
    fingerprint.
    """

    workers: int = Field(ge=0)
