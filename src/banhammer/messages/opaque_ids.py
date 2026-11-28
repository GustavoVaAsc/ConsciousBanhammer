"""Opaque replacements for the raw Discord ids that the source leaves unhashed.

Functional module: one stateless hash.
"""

import hashlib

from banhammer.messages.constants import OPAQUE_ID_HEX_CHARS, IdKind


def opaque_id(kind: IdKind, value: str) -> str:
    """A fixed-length hex digest of `value`, the same for the same kind and value on every run.

    The kind is hashed with the value, so a server and a channel with the same raw id get
    different digests. The digest is not keyed: it hides the raw id from a reader of the
    artifacts, not from someone who already holds the candidate ids and hashes them too.
    """
    digest = hashlib.sha256(f"{kind}:{value}".encode()).hexdigest()
    return digest[:OPAQUE_ID_HEX_CHARS]
