"""Fixed facts shared by every subpackage: the verdict and severity scales, the sanction kinds."""

from collections.abc import Mapping
from datetime import timedelta
from enum import StrEnum
from types import MappingProxyType
from typing import NamedTuple

PARAMS_FILE_NAME = "params.yaml"
CORE_SECTION = "core"

NUMPY_SEED_MODULUS = 2**32
SEED_LIMIT = 2**63
ANNOTATOR_PATTERN = r"^[a-z0-9_-]{1,32}$"
STREAM_KEY_BYTES = 8

COMMIT_HASH_PATTERN = r"^[0-9a-f]{40}$"
MODEL_SNAPSHOT_PATTERNS = ("*.safetensors", "*.json", "*.txt")

PICKLE_WEIGHTS_FILE_NAME = "pytorch_model.bin"
SAFETENSORS_WEIGHTS_FILE_NAME = "model.safetensors"
UNRECORDED_SHA256 = "0" * 64
HASH_CHUNK_BYTES = 1 << 20
CONVERSION_MANIFEST_FILE_NAME = "conversion.json"
STAGING_DIRECTORY_INFIX = ".partial-"


class PickleWeightsPin(NamedTuple):
    """The one commit of a model whose weights are read from a pickle, and that file's sha256."""

    revision: str
    sha256: str


PICKLE_ONLY_WEIGHTS: Mapping[str, PickleWeightsPin] = MappingProxyType(
    {
        "microsoft/mdeberta-v3-base": PickleWeightsPin(
            revision="a0484667b22365f84929a935b5e50a51f71f159d",  # pragma: allowlist secret
            sha256="6f89419baf0f1aaad5cab7d53901e36a8c1af8f6b4ab58b15db9af32df656ead",
        ),
        "jhu-clsp/mmBERT-base": PickleWeightsPin(
            revision="c5955035435e2bf121cde7f3c8863ef52ff35d82",  # pragma: allowlist secret
            sha256="8ea64ec1ea4eb8fca0fc14b69a2ae571de6bfbc25fd214bb932dd4aba6a3a04e",
        ),
        "unitary/multilingual-toxic-xlm-roberta": PickleWeightsPin(
            revision="4ad6f5c104d9ce813a1a2f33cac0c5b579ef6ee5",  # pragma: allowlist secret
            sha256="52b8d8b84f25e00f4936a79b429ebf13116ea9a0128af8125b16bd6bd1cf8abc",
        ),
    }
)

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

PRIVATE_DIRECTORY_MODE = 0o700

# D43: text shown to the judge verbatim must not hold a chat-template special token
CHAT_TEMPLATE_MARKERS = ("<|", "|>")

PAIR_ID_SEPARATOR = "|"
SYNTHETIC_CHANNEL_ID = "synthetic"
TEMPLATE_SPECIAL_CHARACTERS = "<>|"
EXAMPLE_ID_PATTERN = r"^[a-z0-9][a-z0-9_.-]{0,63}$"
