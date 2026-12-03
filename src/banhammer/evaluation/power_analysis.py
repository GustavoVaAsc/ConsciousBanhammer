"""The sample-size sweeps of the power simulation: one factor at a time around the base design."""

import logging

from banhammer.core.seeding import Seeder
from banhammer.evaluation.constants import CLAIM_SWEEPS, POWER_STREAM_PREFIX, Claim, Sweep
from banhammer.evaluation.power_records import (
    ClaimPower,
    PowerReport,
    RequiredSize,
    SweepPoint,
    SweepResult,
)
from banhammer.evaluation.power_settings import PowerSettings, StudyDesign
from banhammer.evaluation.power_simulator import DesignSimulator

logger = logging.getLogger(__name__)


class PowerAnalysis:
    """Runs the base design and a sweep of each factor of the grid, and reads the sizes needed.

    A sweep changes one factor of the base design (pairs per ruleset, held-out rulesets, seen
    rulesets, contrast pairs) and keeps the rest, so each answers how many of that factor a claim
    needs. The base value of the factor is one of its points. Every design has its own random
    stream named by its values, so its result does not depend on which other designs are in the
    grid, and a design that two sweeps share, the base first of all, is simulated once.
    """

    def __init__(
        self,
        settings: PowerSettings,
        simulator: DesignSimulator,
        seeder: Seeder,
        *,
        channel_level: bool,
    ) -> None:
        """Take the section, the simulator of one design, and the source of random streams."""
        self._settings = settings
        self._simulator = simulator
        self._seeder = seeder
        self._channel_level = channel_level
        self._cache: dict[StudyDesign, tuple[ClaimPower, ...]] = {}

    def run(self) -> PowerReport:
        """Simulate the base design and every sweep of the grid."""
        grid = self._settings.grid
        return PowerReport(
            alpha=self._settings.alpha,
            target_power=self._settings.target_power,
            n_simulations=self._settings.n_simulations,
            n_bootstrap=self._settings.n_bootstrap,
            channel_level=self._channel_level,
            base=self._point(self._settings.design, value=None),
            sweeps=tuple(
                self._sweep(factor, values)
                for factor in Sweep
                if (values := getattr(grid, factor.value))
            ),
        )

    def _sweep(self, factor: Sweep, values: tuple[int, ...]) -> SweepResult:
        base = self._settings.design
        points = tuple(
            self._point(self._settings.grid.design_at(base, factor.value, value), value)
            for value in sorted({*values, self._base_value(base, factor)})
        )
        return SweepResult(
            factor=factor,
            points=points,
            required=tuple(
                RequiredSize(claim=claim, smallest_adequate=self._smallest_adequate(points, claim))
                for claim, factors in CLAIM_SWEEPS.items()
                if factor in factors
            ),
        )

    @staticmethod
    def _base_value(base: StudyDesign, factor: Sweep) -> int:
        """The base value of a factor; a null held-out share is the even share it stands for."""
        if factor is Sweep.HELDOUT_PAIRS_PER_RULESET:
            return base.held_out_pairs_per_ruleset
        return int(getattr(base, factor.value))

    def _point(self, design: StudyDesign, value: int | None) -> SweepPoint:
        if design.outer_folds is not None:
            design = design.model_copy(
                update={"heldout_pairs_per_ruleset": design.held_out_pairs_per_ruleset}
            )
        if design not in self._cache:
            logger.info("simulating design %s", design.model_dump())
            rng = self._seeder.numpy_generator(f"{POWER_STREAM_PREFIX}:{design.model_dump_json()}")
            self._cache[design] = self._simulator.simulate(design, rng)
        return SweepPoint(
            value=value, design=design, n_pairs=design.n_pairs, claims=self._cache[design]
        )

    @staticmethod
    def _smallest_adequate(points: tuple[SweepPoint, ...], claim: Claim) -> int | None:
        for point in points:
            if any(item.claim is claim and item.adequate for item in point.claims):
                return point.value
        return None
