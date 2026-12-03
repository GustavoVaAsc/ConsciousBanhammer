"""The `power` section of `params.yaml` (S7 power simulation, doc 4.4) and its `evaluation` view."""

from dataclasses import dataclass
from pathlib import Path
from typing import Self

from pydantic import (
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    ValidationError,
    model_validator,
)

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


@dataclass(frozen=True)
class Stratum:
    """Rulesets of a study that share one share of pairs: how many, and the pairs of each."""

    rulesets: int
    pairs_per_ruleset: int

    @property
    def n_pairs(self) -> int:
        """The pairs of the stratum."""
        return self.rulesets * self.pairs_per_ruleset


class StudyDesign(SettingsModel):
    """The size of one study: rulesets, pairs per ruleset and contrast pairs.

    Without `outer_folds` the study is the D38 hold-out: `heldout_rulesets` and `seen_rulesets`
    each hold `pairs_per_ruleset` pairs. With `outer_folds` it is the cross-validation of D42:
    each of `heldout_rulesets` rulesets is held out in one fold and seen on the others, so there
    are no separate seen rulesets and `seen_rulesets` is 0. A ruleset has `pairs_per_ruleset`
    pairs in all, `heldout_pairs_per_ruleset` of them in the channels of the fold that holds it
    out (null: the even share, `pairs_per_ruleset / outer_folds`) and the rest split evenly over
    the other folds. In a hold-out pairs are spread over channels of `pairs_per_channel` pairs of
    their own ruleset; in a cross-validation the channels of a fold are shared by all the pairs
    of the fold, whatever their ruleset (`SyntheticStudy`). `contrast_pairs` are counted apart:
    each is one message under two rulesets, two rows of the evaluation frame (proposal 4.5).
    """

    outer_folds: int | None = Field(ge=2)
    heldout_rulesets: PositiveInt
    seen_rulesets: NonNegativeInt
    pairs_per_ruleset: PositiveInt
    heldout_pairs_per_ruleset: PositiveInt | None
    pairs_per_channel: PositiveInt
    contrast_pairs: PositiveInt

    @model_validator(mode="after")
    def folds_split_the_pairs_and_leave_no_extra_seen_rulesets(self) -> Self:
        """A hold-out has seen rulesets; a cross-validation has none and splits pairs by fold."""
        if self.outer_folds is None:
            self._require(self.seen_rulesets > 0, "a hold-out design needs seen_rulesets above 0")
            self._require(
                self.heldout_pairs_per_ruleset is None,
                "a hold-out design has no heldout_pairs_per_ruleset",
            )
            return self
        self._require(
            self.seen_rulesets == 0,
            "a cross-validation design has no separate seen_rulesets, so it must be 0",
        )
        folds = self.outer_folds
        held = self.held_out_pairs_per_ruleset
        other = self.pairs_per_ruleset - held
        self._require(
            self.pairs_per_ruleset >= folds, "pairs_per_ruleset must give each fold a pair"
        )
        self._require(
            self.heldout_pairs_per_ruleset is not None or not self.pairs_per_ruleset % folds,
            f"pairs_per_ruleset {self.pairs_per_ruleset} must divide evenly over {folds} folds",
        )
        self._require(
            held * folds >= self.pairs_per_ruleset and other >= 0,
            "heldout_pairs_per_ruleset must be between the even share and pairs_per_ruleset",
        )
        self._require(
            other % (folds - 1) == 0,
            "pairs_per_ruleset minus heldout_pairs_per_ruleset must divide evenly over the "
            "other folds",
        )
        return self

    @staticmethod
    def _require(condition: bool, message: str) -> None:
        if not condition:
            raise ValueError(message)

    @property
    def held_out_pairs_per_ruleset(self) -> int:
        """The pairs a ruleset has where it is held out: all of them in a hold-out."""
        if self.outer_folds is None:
            return self.pairs_per_ruleset
        if self.heldout_pairs_per_ruleset is None:
            return self.pairs_per_ruleset // self.outer_folds
        return self.heldout_pairs_per_ruleset

    @property
    def pairs_per_other_fold(self) -> int:
        """The pairs a ruleset has in each fold that does not hold it out (cross-validation)."""
        if self.outer_folds is None:
            return 0
        return (self.pairs_per_ruleset - self.held_out_pairs_per_ruleset) // (self.outer_folds - 1)

    @property
    def held_out_stratum(self) -> Stratum:
        """The held-out rulesets and the pairs each has in the fold that holds it out."""
        return Stratum(self.heldout_rulesets, self.held_out_pairs_per_ruleset)

    @property
    def seen_stratum(self) -> Stratum:
        """The seen rulesets and their pairs; under folds, the held-out rulesets on other folds."""
        if self.outer_folds is None:
            return Stratum(self.seen_rulesets, self.pairs_per_ruleset)
        return Stratum(
            self.heldout_rulesets, self.pairs_per_ruleset - self.held_out_pairs_per_ruleset
        )

    @property
    def n_pairs(self) -> int:
        """The ordinary pairs of the study, held-out and seen."""
        return self.held_out_stratum.n_pairs + self.seen_stratum.n_pairs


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
    heldout_pairs_per_ruleset: tuple[PositiveInt, ...]
    heldout_rulesets: tuple[PositiveInt, ...]
    seen_rulesets: tuple[PositiveInt, ...]
    contrast_pairs: tuple[PositiveInt, ...]

    @staticmethod
    def design_at(base: StudyDesign, factor: str, value: int) -> StudyDesign:
        """`base` with `factor` at `value`, validated like any design.

        Raises:
            ValidationError: The value makes the design invalid, as a seen-ruleset count does for
                a cross-validation base.
        """
        return StudyDesign.model_validate(base.model_dump() | {factor: value})

    def designs_around(self, base: StudyDesign) -> list[StudyDesign]:
        """Every design of a sweep: `base` with one factor at one of its values."""
        return [
            self.design_at(base, factor, value)
            for factor, values in self.model_dump().items()
            for value in values
        ]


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

    @model_validator(mode="after")
    def every_design_of_the_grid_is_valid(self) -> Self:
        """The sweeps must not make an invalid design, such as seen rulesets under folds."""
        try:
            self.grid.designs_around(self.design)
        except ValidationError as error:
            message = f"a design of the grid is invalid: {error}"
            raise ValueError(message) from error
        return self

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
