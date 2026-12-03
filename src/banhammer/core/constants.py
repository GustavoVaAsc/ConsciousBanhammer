"""Fixed facts shared by every subpackage: the verdict and severity scales, the sanction kinds."""

from collections.abc import Mapping
from datetime import timedelta
from enum import StrEnum
from types import MappingProxyType

PARAMS_FILE_NAME = "params.yaml"
CORE_SECTION = "core"

NUMPY_SEED_MODULUS = 2**32
SEED_LIMIT = 2**63
STREAM_KEY_BYTES = 8

COMMIT_HASH_PATTERN = r"^[0-9a-f]{40}$"
MODEL_SNAPSHOT_PATTERNS = ("*.safetensors", "*.json", "*.txt")

SEVERITY_MIN = 0
SEVERITY_MAX = 3
SEVERITIES = tuple(range(SEVERITY_MIN, SEVERITY_MAX + 1))


class Verdict(StrEnum):
    """Ordinal verdict of a message against a ruleset, from V0 (no violation) to V3."""

    V0 = "V0"
    V1 = "V1"
    V2 = "V2"
    V3 = "V3"

    @property
    def ordinal(self) -> int:
        """Position on the scale: 0 for V0 up to 3 for V3."""
        return VERDICT_ORDINALS[self]

    @property
    def valid_severities(self) -> frozenset[int]:
        """Severities this verdict admits (D7)."""
        return VALID_SEVERITIES[self]

    def admits(self, severity: int) -> bool:
        """Whether the pair (this verdict, severity) lies on the valid grid (D7)."""
        return severity in self.valid_severities


VALID_SEVERITIES: Mapping[Verdict, frozenset[int]] = MappingProxyType(
    {
        Verdict.V0: frozenset({0}),
        Verdict.V1: frozenset({1, 2}),
        Verdict.V2: frozenset({1, 2, 3}),
        Verdict.V3: frozenset({1, 2, 3}),
    }
)

VERDICT_ORDINALS: Mapping[Verdict, int] = MappingProxyType(
    {verdict: ordinal for ordinal, verdict in enumerate(Verdict)}
)


class Language(StrEnum):
    """Languages of the project: every ruleset and every kept message is English or Spanish."""

    EN = "en"
    ES = "es"


class SanctionKind(StrEnum):
    """The kinds of sanction a sanction ladder may hold, from the mildest to the strictest (D41).

    A ladder holds only these. Human review and the answer to a person in distress are not
    sanctions; the policy engine keeps them (D31, D32, D40) and no ladder can name them.
    """

    CONTENT_ACTION = "content_action"
    TIMEOUT = "timeout"
    BAN = "ban"

    @property
    def rank(self) -> int:
        """Position on the order of kinds: 0 for a content action up to 2 for a ban."""
        return SANCTION_KIND_RANKS[self]


SANCTION_KIND_RANKS: Mapping[SanctionKind, int] = MappingProxyType(
    {kind: rank for rank, kind in enumerate(SanctionKind)}
)
KINDS_WITHOUT_DURATION = frozenset({SanctionKind.CONTENT_ACTION, SanctionKind.BAN})
SANCTION_DURATION_PATTERN = (
    r"P(?:(?P<days>[0-9]{1,4})D)?(?:T(?=[0-9])(?:(?P<hours>[0-9]{1,4})H)?"
    r"(?:(?P<minutes>[0-9]{1,4})M)?(?:(?P<seconds>[0-9]{1,4})S)?)?"
)
MAX_TIMEOUT = timedelta(days=28)
MAX_PRIOR_BANDS = 10

CLIP_LIMIT = 40
CLIP_ITEMS = 5
