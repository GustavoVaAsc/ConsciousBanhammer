"""The sanction ladder: the lookup table of the engine (proposal 5.3, D8, D41)."""

from bisect import bisect_right

from banhammer.core.sanctions import Sanction, SanctionLadderSpec


class SanctionLadder:
    """Looks up the sanction of a V2 verdict from its severity and the prior violations.

    One instance serves the standard ladder of `params.yaml` and one serves each community that
    brings its own in the `sanctions` block of its ruleset (D41). The engine asks it for a
    sanction and nothing else, so it does not know which of the two it is.
    """

    def __init__(self, spec: SanctionLadderSpec) -> None:
        """Take the validated ladder."""
        self._floors = spec.prior_band_floors
        self._cells = spec.timeouts

    def band_of(self, prior_violations: int) -> int:
        """The index of the band that holds `prior_violations`."""
        return bisect_right(self._floors, prior_violations) - 1

    def sanction_for(self, severity: int, prior_violations: int) -> Sanction:
        """The sanction for a V2 verdict of `severity` after `prior_violations` earlier ones."""
        return self._cells[severity][self.band_of(prior_violations)]
