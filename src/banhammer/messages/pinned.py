"""Types of the pins that `params.yaml` holds for downloads, which a run refuses while unset.

Functional module: stateless validators behind two annotated types.
"""

from typing import Annotated

from pydantic import AfterValidator, Field

from banhammer.core.constants import COMMIT_HASH_PATTERN
from banhammer.messages.constants import SHA256_PATTERN, UNPINNED_REVISION, ZERO_SHA256


def _require_pinned_commit(value: str) -> str:
    if value == UNPINNED_REVISION:
        message = "revision not pinned: it is still the all-zero placeholder, set the commit hash"
        raise ValueError(message)
    return value


def _require_pinned_checksum(value: str) -> str:
    if value == ZERO_SHA256:
        message = "checksum not pinned: it is still the all-zero placeholder, set the sha256"
        raise ValueError(message)
    return value


PinnedCommit = Annotated[
    str, Field(pattern=COMMIT_HASH_PATTERN), AfterValidator(_require_pinned_commit)
]
PinnedChecksum = Annotated[
    str, Field(pattern=SHA256_PATTERN), AfterValidator(_require_pinned_checksum)
]
