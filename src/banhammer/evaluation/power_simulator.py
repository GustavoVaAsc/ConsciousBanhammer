"""Power of every claim at one study design, by simulating studies and bootstrapping each."""

from math import sqrt

import numpy as np

from banhammer.evaluation.bootstrap import ClusterBootstrap
from banhammer.evaluation.constants import Claim
from banhammer.evaluation.power_decisions import GAIN_COMPARISONS, detected_claims
from banhammer.evaluation.power_records import ClaimPower
from banhammer.evaluation.power_settings import StudyDesign
from banhammer.evaluation.power_study import SyntheticStudy


class DesignSimulator:
    """Estimates the power of the claims of proposal 7.7 at a study design.

    One simulated study is drawn from `SyntheticStudy`, analysed with the same `ClusterBootstrap`
    the real analysis runs, and each claim is marked detected or not. The power of a claim is the
    share of studies in which it is detected. The generator is given by the caller (H12).
    """

    def __init__(
        self,
        study: SyntheticStudy,
        bootstrap: ClusterBootstrap,
        n_simulations: int,
        target_power: float,
    ) -> None:
        """Take the synthetic study, the bootstrap that decides, and the size and goal."""
        self._study = study
        self._bootstrap = bootstrap
        self._n_simulations = n_simulations
        self._target_power = target_power

    def simulate(self, design: StudyDesign, rng: np.random.Generator) -> tuple[ClaimPower, ...]:
        """The power of every claim at `design`, in the order of `Claim`."""
        detections = dict.fromkeys(Claim, 0)
        for _ in range(self._n_simulations):
            for claim, detected in self._study_outcome(design, rng).items():
                detections[claim] += detected
        return tuple(self._power(claim, count) for claim, count in detections.items())

    def _study_outcome(self, design: StudyDesign, rng: np.random.Generator) -> dict[Claim, bool]:
        held_out = self._bootstrap.run(
            self._study.held_out(design, rng), rng, comparisons=GAIN_COMPARISONS
        )
        seen = self._bootstrap.run(self._study.seen(design, rng), rng)
        contrast = self._bootstrap.run(
            self._study.contrast(design, rng), rng, comparisons=GAIN_COMPARISONS
        )
        return detected_claims(held_out, seen, contrast)

    def _power(self, claim: Claim, n_detected: int) -> ClaimPower:
        power = n_detected / self._n_simulations
        return ClaimPower(
            claim=claim,
            power=power,
            standard_error=sqrt(power * (1.0 - power) / self._n_simulations),
            n_detected=n_detected,
            adequate=power >= self._target_power,
        )
