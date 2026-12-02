"""Exceptions of the pairing subpackage."""

from banhammer.core.errors import BanhammerError


class PairingError(BanhammerError):
    """Base class of the exceptions of the pairing subpackage."""


class PartitionError(PairingError):
    """The rulesets or messages cannot be split into the configured partitions."""


class SplitInvariantError(PairingError):
    """The split invariant suite failed, ran nothing, or skipped a test."""


class ArtifactError(PairingError):
    """A pairing artifact or one of its inputs is missing or unreadable."""


class ExclusionCoverageError(PairingError):
    """The exclusion flags and the message pool do not list the same messages."""
