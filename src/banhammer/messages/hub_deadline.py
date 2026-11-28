"""A wall-clock bound on the one hub call that the library leaves without a timeout.

Functional module: one stateless helper.

`huggingface_hub` 2.4.0 sends the paged tree listing of `list_repo_tree` with `timeout=None`
(`_paginate_pages` in
https://github.com/huggingface/huggingface_hub/blob/v2.4.0/src/huggingface_hub/utils/_pagination.py)
and builds its HTTP client with `timeout=None`
(`default_client_factory` in
https://github.com/huggingface/huggingface_hub/blob/v2.4.0/src/huggingface_hub/utils/_http.py),
and a client-level timeout is overridden by that per-request `None`. Only a deadline outside the
library bounds the listing (H16). The file downloads do not need it: they go through
`hf_hub_download`, whose requests the library does bound (see `source_download`).
"""

import threading
from collections.abc import Callable
from concurrent.futures import Future, wait

from banhammer.messages.errors import SourceDownloadError


def call_within[ResultT](seconds: float, call: Callable[[], ResultT], action: str) -> ResultT:
    """Run `call` in a daemon thread and return its result, or fail when `seconds` pass first.

    The thread cannot be killed, so after a timeout `call` may still be running. It is a daemon
    thread, so it never keeps the interpreter alive, but it is not stopped either: use this only
    for a call that reads and writes nothing (the file listing), and end the process after the
    `SourceDownloadError` instead of carrying on. Any exception `call` raises, `BaseException`
    included, is re-raised here, unchanged, so the wait never runs to the full limit because of
    an error.

    Raises:
        SourceDownloadError: `call` did not finish within `seconds`. The message names `action`
            and the limit.
    """
    outcome: Future[ResultT] = Future()

    def run() -> None:
        try:
            outcome.set_result(call())
        # https://docs.python.org/3/library/concurrent.futures.html: hand every error to the waiter
        except BaseException as error:  # noqa: BLE001
            outcome.set_exception(error)

    threading.Thread(target=run, daemon=True).start()
    done, _ = wait([outcome], timeout=seconds)
    if not done:
        message = f"{action} did not finish within {seconds:g} s"
        raise SourceDownloadError(message)
    return outcome.result()
