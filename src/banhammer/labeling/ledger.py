"""Opens the dollar ledger of the hosted judge, and makes a new one a deliberate, single act.

Functional module: one stateless guard shared by the Step-B comparison and the hosted labelling.
"""

from pathlib import Path

from banhammer.labeling.call_cache import CallCache
from banhammer.labeling.errors import CallCacheMissingError, LedgerExistsError, LedgerMissingError


def open_ledger(path: Path, *, start_new_ledger: bool) -> CallCache:
    """Open the hosted call cache at `path`, the ledger the dollar cap is counted from.

    A new file holds no spending, so a fresh clone, a temporary DVC workspace or a changed cache
    directory would start the cap again from zero. An existing ledger is therefore opened without
    creating anything (the open call itself fails on a missing file, so no check can go stale
    before a creation), and a new one is made only when `start_new_ledger` says the owner wants
    it. The switch works once: with it true and a ledger already there, the run stops, so the
    ledger's total is never forgotten by leaving the switch on.

    Raises:
        LedgerMissingError: The ledger does not exist and `start_new_ledger` is false.
        LedgerExistsError: A ledger exists and `start_new_ledger` is true.
    """
    if start_new_ledger:
        if path.exists() or path.is_symlink():
            message = (
                f"the dollar ledger {path} already exists, and a new one would forget its "
                "spending: set openrouter.start_new_ledger back to false in params.yaml"
            )
            raise LedgerExistsError(message)
        return CallCache(path)
    try:
        return CallCache(path, create=False)
    except CallCacheMissingError as error:
        message = (
            f"the dollar ledger {path} does not exist, and a new one would start the spending "
            "cap again from $0: restore it (it is never in DVC's cache), or set "
            "openrouter.start_new_ledger to true in params.yaml if this workspace has spent "
            "nothing yet"
        )
        raise LedgerMissingError(message) from error
