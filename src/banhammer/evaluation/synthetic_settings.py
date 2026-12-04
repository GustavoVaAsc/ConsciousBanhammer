"""The `evaluation_synthetic` section of `params.yaml`: the synthetic predictions of the report.

The synthetic data exists to run the evaluation report end to end before real predictions do. It
holds no real message and says nothing about any model.
"""

from pathlib import Path
from typing import Self

from pydantic import Field, model_validator

from banhammer.core.constants import SEED_LIMIT
from banhammer.core.settings import SettingsModel
from banhammer.evaluation.constants import N_VERDICTS, SOURCE_NAME_PATTERN
from banhammer.evaluation.report_settings import ModelName

PROBABILITY_SUM_PLACES = 1e-9


class SyntheticSource(SettingsModel):
    """A source of messages: its share, how likely a message of it entered the sample, its verdicts.

    `inclusion_probability` is what the sampling table gives the pairs of the source (D44), and
    `verdict_probabilities` the distribution of their gold verdict V0 to V3: a mined or external
    source holds far more violations than the random stratum.
    """

    name: str = Field(pattern=SOURCE_NAME_PATTERN)
    share: float = Field(gt=0.0, le=1.0)
    inclusion_probability: float = Field(gt=0.0, le=1.0)
    verdict_probabilities: tuple[float, ...] = Field(min_length=N_VERDICTS, max_length=N_VERDICTS)

    @model_validator(mode="after")
    def verdict_probabilities_are_a_distribution(self) -> Self:
        """The four verdict probabilities are not negative and sum to 1."""
        total = sum(self.verdict_probabilities)
        if min(self.verdict_probabilities) < 0.0 or abs(total - 1.0) > PROBABILITY_SUM_PLACES:
            message = f"source '{self.name}': verdict_probabilities are not a distribution"
            raise ValueError(message)
        return self


class SyntheticModel(SettingsModel):
    """A synthetic model: how often its verdict is right and how confident its probabilities are.

    The top probability is `0.5 + 0.5 * u ** confidence_power` for a uniform `u`: a power below 1
    makes the model overconfident, above 1 underconfident.
    """

    name: ModelName
    accuracy: float = Field(ge=0.0, le=1.0)
    confidence_power: float = Field(gt=0.0)


class SyntheticSettings(SettingsModel):
    """The size and content of the synthetic study.

    Each of `n_rulesets` rulesets (English and Spanish alternately) is held out in one of
    `n_folds` folds. Each fold tests every ruleset on `channels_per_fold` channels of each
    language, with `messages_per_channel` messages each, paired with the rulesets of the message's
    language. `fairness_share` is the share of messages that belong to a fairness slice.
    """

    seed: int = Field(ge=0, lt=SEED_LIMIT)
    output_dir: Path
    n_folds: int = Field(ge=2)
    n_rulesets: int = Field(ge=2)
    rules_per_ruleset: int = Field(ge=2)
    channels_per_fold: int = Field(ge=1)
    messages_per_channel: int = Field(ge=2)
    fairness_share: float = Field(ge=0.0, le=1.0)
    sources: tuple[SyntheticSource, ...] = Field(min_length=1)
    models: tuple[SyntheticModel, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def shares_sum_to_one_and_names_are_unique(self) -> Self:
        """The source shares sum to 1, and the sources and the models each have distinct names."""
        if abs(sum(source.share for source in self.sources) - 1.0) > PROBABILITY_SUM_PLACES:
            message = "the shares of the sources do not sum to 1"
            raise ValueError(message)
        if len({source.name for source in self.sources}) != len(self.sources):
            message = "a source is named twice"
            raise ValueError(message)
        if len({model.name for model in self.models}) != len(self.models):
            message = "a model is named twice"
            raise ValueError(message)
        return self
