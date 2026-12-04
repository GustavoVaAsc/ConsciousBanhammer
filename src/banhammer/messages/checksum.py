"""The sha256 of a local file, checked against the pin that `params.yaml` records.

Functional module: stateless file hashing.
"""

import hashlib
from pathlib import Path

from banhammer.messages.constants import HASH_CHUNK_BYTES
from banhammer.messages.errors import MiningError


def sha256_of(path: Path) -> str:
    """The hex sha256 of the file at `path`, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_checksum(path: Path, expected: str) -> None:
    """Fail unless the file at `path` exists and has the sha256 `expected`.

    Raises:
        MiningError: The file is missing or its sha256 differs; the message names the file and
            both digests, never its content.
    """
    if not path.is_file():
        message = f"{path}: the pinned file is missing, fetch it as the runbook says"
        raise MiningError(message)
    actual = sha256_of(path)
    if actual != expected:
        message = f"{path}: sha256 is {actual}, but params.yaml pins {expected}"
        raise MiningError(message)
