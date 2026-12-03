"""The `power` section of `params.yaml` (S7 power simulation, doc 4.4) and its `evaluation` view."""

from pathlib import Path
from typing import Self

from pydantic import ConfigDict, Field, PositiveInt, model_validator

from banhammer.core.constants import SEED_LIMIT
from banhammer.core.settings import SettingsModel
from banhammer.evaluation.constants import (
    UNUSED_CALIBRATION_BINS,
    UNUSED_MIN_RULESETS,
    UNUSED_SLICE_FLOOR,
)
from banhammer.evaluation.settings import EvaluationSettings


class BootstrapShape(SettingsModel):
    """The one `evaluation` key the simulation reads: whether channels are a bootstrap level.

    The simulation decides "detected" with the bootstrap the analysis will run, so it follows
    `evaluation.channel_level`; the view ignores the other keys of the section.
    """

    model_config = ConfigDict(extra="ignore")

    channel_level: bool


class StudyDesign(SettingsModel):
    """The size of one study: rulesets, pairs per ruleset and contrast pairs.

    Held-out and seen rulesets each hold `pairs_per_ruleset` pairs, spread over channels of
    `pairs_per_channel` pairs. `contrast_pairs` are counted apart from them: each is one message
    under two rulesets, two rows of the evaluation frame (proposal 4.5).
    """

    heldout_rulesets: PositiveInt
    seen_rulesets: PositiveInt
    pairs_per_ruleset: PositiveInt
    pairs_per_channel: PositiveInt
    contrast_pairs: PositiveInt

    @property
    def n_pairs(self) -> int:
        """The ordinary pairs of the study, held-out and seen."""
        return (self.heldout_rulesets + self.seen_rulesets) * self.pairs_per_ruleset


class EffectSizes(SettingsModel):
    """The true accuracies behind the claims of proposal 7.7.

    `heldout_accuracy` and `seen_accuracy` are those of the model on held-out and seen rulesets;
    the flat baseline and Llama Guard score `gain_over_flat` and `gain_over_llama_guard` below
    the model on held-out pairs. `contrast_accuracy` and `llama_guard_contrast_accuracy` are the
    shares of contrast pairs the model and Llama Guard solve; the flat baseline solves none.
    Setting a gain to 0, or `seen_accuracy` to `heldout_accuracy`, gives a claim that is false.
    """

    heldout_accuracy: float = Field(gt=0, lt=1)
    gain_over_flat: float = Field(ge=0)
    gain_over_llama_guard: float = Field(ge=0)
    seen_accuracy: float = Field(gt=0, lt=1)
    contrast_accuracy: float = Field(gt=0, lt=1)
    llama_guard_contrast_accuracy: float = Field(gt=0, lt=1)

    @model_validator(mode="after")
    def baselines_stay_above_zero(self) -> Self:
        """Each baseline must keep a positive held-out accuracy."""
        if max(self.gain_over_flat, self.gain_over_llama_guard) >= self.heldout_accuracy:
            message = "a gain must be smaller than the held-out accuracy"
            raise ValueError(message)
        return self


class ClusterCorrelation(SettingsModel):
    """How outcomes correlate within clusters and across systems, on the latent probit scale.

    `icc_ruleset` and `icc_channel` are the shares of the latent variance of a pair outcome that
    come from its ruleset and from its channel within the ruleset. `cluster_agreement` and
    `pair_agreement` are the correlation between two systems of the effect of the same ruleset or
    channel, and of the same pair. The higher they are, the more a paired comparison removes of
    the cluster and pair variance; `cluster_agreement` also sets how much the gain of a system
    over another varies from ruleset to ruleset.
    """

    icc_ruleset: float = Field(ge=0, lt=1)
    icc_channel: float = Field(ge=0, lt=1)
    cluster_agreement: float = Field(ge=0, le=1)
    pair_agreement: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def clusters_leave_pair_variance(self) -> Self:
        """The two cluster shares must leave a positive share to the pair itself."""
        if self.icc_ruleset + self.icc_channel >= 1:
            message = "icc_ruleset and icc_channel must sum to less than 1"
            raise ValueError(message)
        return self


class PowerGrid(SettingsModel):
    """The values each factor takes in its sweep, with the other factors at `StudyDesign`.

    An empty tuple skips the sweep. The base design is always simulated, and is the point of each
    sweep at the base value of its factor.
    """

    pairs_per_ruleset: tuple[PositiveInt, ...]
    heldout_rulesets: tuple[PositiveInt, ...]
    seen_rulesets: tuple[PositiveInt, ...]
    contrast_pairs: tuple[PositiveInt, ...]


class PowerSettings(SettingsModel):
    """Tunables of the power simulation (doc 4.4, proposal 7.6 and 7.7).

    A claim is detected when the `1 - alpha` percentile interval of the bootstrap excludes 0 in
    the claimed direction; its power is the share of `n_simulations` synthetic studies in which
    it is, and it is adequate when that reaches `target_power`. Each study is bootstrapped
    `n_bootstrap` times, far fewer than the analysis will use, to keep the simulation cheap.
    """

    output_dir: Path
    seed: int = Field(ge=0, lt=SEED_LIMIT)
    alpha: float = Field(gt=0, lt=1)
    target_power: float = Field(gt=0, lt=1)
    n_simulations: PositiveInt
    n_bootstrap: PositiveInt
    design: StudyDesign
    effects: EffectSizes
    correlation: ClusterCorrelation
    grid: PowerGrid

    def bootstrap_settings(self, shape: BootstrapShape) -> EvaluationSettings:
        """The settings of the bootstrap that decides detection, with this section's size and level.

        The slice floor, calibration bins and ruleset floor are read by no step of the
        simulation, so they take fixed placeholders.
        """
        return EvaluationSettings(
            n_resamples=self.n_bootstrap,
            confidence_level=1.0 - self.alpha,
            min_slice_size=UNUSED_SLICE_FLOOR,
            calibration_bins=UNUSED_CALIBRATION_BINS,
            min_rulesets=UNUSED_MIN_RULESETS,
            channel_level=shape.channel_level,
        )
