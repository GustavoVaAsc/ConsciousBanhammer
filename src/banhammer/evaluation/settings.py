"""The `evaluation` section of `params.yaml`: bootstrap size, confidence, slice floor, ECE bins."""

from pydantic import Field

from banhammer.core.settings import SettingsModel


class EvaluationSettings(SettingsModel):
    """Tunables of the evaluation (proposal 7.6, doc 7.3).

    `n_resamples` is the number of bootstrap draws (2,000 to 10,000 in doc 7.3), and
    `confidence_level` the coverage of the percentile intervals. A slice with fewer than
    `min_slice_size` pairs is reported as too small and not computed. `calibration_bins` is the
    number of equal-width confidence bins of the expected calibration error (D9).

    `min_rulesets` is the fewest rulesets an interval should rest on: a result over fewer is
    still computed and is flagged `few_rulesets`. `channel_level` adds the channel as a middle
    level of the bootstrap (rulesets, then channels within each, then pairs within each);
    switching it off gives the two-level bootstrap of proposal 7.6, so the gain of the third
    level can be measured.
    """

    n_resamples: int = Field(ge=1)
    confidence_level: float = Field(gt=0.0, lt=1.0)
    min_slice_size: int = Field(ge=1)
    calibration_bins: int = Field(ge=1)
    min_rulesets: int = Field(ge=1)
    channel_level: bool
