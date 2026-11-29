"""Reads that turn the I/O and polars errors of a missing or damaged artifact into one error.

Functional module: one stateless wrapper around a read.
"""

from collections.abc import Callable

import polars as pl

from banhammer.pairing.errors import ArtifactError


def guarded_read[ResultT](label: str, read: Callable[[], ResultT]) -> ResultT:
    """Return `read()`, or raise `ArtifactError` naming `label` and the class of the failure.

    The polars message is dropped, so a failure to read a file never quotes a row (H12).

    Raises:
        ArtifactError: The read raised an `OSError` or a polars error.
    """
    try:
        return read()
    except (OSError, pl.exceptions.PolarsError) as error:
        message = f"{label}: cannot read artifact: {type(error).__name__}"
        raise ArtifactError(message) from error
