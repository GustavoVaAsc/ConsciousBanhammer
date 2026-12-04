"""Exceptions of the pairing subpackage."""

from banhammer.core.errors import BanhammerError


class PairingError(BanhammerError):
    """Base class of the exceptions of the pairing subpackage."""


class PartitionError(PairingError):
    """The rulesets or messages cannot be split into the configured partitions."""


class QuotaError(PairingError):
    """The channels of a fold cannot supply the pairs a ruleset is owed in it."""


class SplitInvariantError(PairingError):
    """The split invariant suite failed, ran nothing, or skipped a test."""


class ArtifactError(PairingError):
    """A pairing artifact or one of its inputs is missing or unreadable."""


class ExclusionCoverageError(PairingError):
    """The exclusion flags and the message pool do not list the same messages."""


class InclusionProbabilityError(PairingError):
    """A pair's inclusion probability came out above 1, so the design is inconsistent."""
