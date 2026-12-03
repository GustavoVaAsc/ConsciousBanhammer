"""Records the power simulation returns and writes: power per claim, sweeps and sizes needed."""

from banhammer.evaluation.constants import Claim, Sweep
from banhammer.evaluation.power_settings import StudyDesign
from banhammer.evaluation.records import Record


class ClaimPower(Record):
    """The estimated power of one claim at one design.

    `power` is `n_detected` over the simulated studies, `standard_error` its Monte Carlo error,
    and `adequate` says it reaches the target power.
    """

    claim: Claim
    power: float
    standard_error: float
    n_detected: int
    adequate: bool


class SweepPoint(Record):
    """The claims at one design; `n_pairs` counts ordinary pairs only.

    `value` is the value the swept factor takes at this design, and `None` for the base design.
    """

    value: int | None
    design: StudyDesign
    n_pairs: int
    claims: tuple[ClaimPower, ...]


class RequiredSize(Record):
    """The smallest grid value of a factor at which a claim is adequately powered.

    `smallest_adequate` is `None` when no value of the grid reaches the target power.
    """

    claim: Claim
    smallest_adequate: int | None


class SweepResult(Record):
    """One factor swept over its grid, with the others at the base design."""

    factor: Sweep
    points: tuple[SweepPoint, ...]
    required: tuple[RequiredSize, ...]


class PowerReport(Record):
    """The whole power simulation: the base design, then one sweep per factor of the grid."""

    alpha: float
    target_power: float
    n_simulations: int
    n_bootstrap: int
    channel_level: bool
    base: SweepPoint
    sweeps: tuple[SweepResult, ...]
