import threading
import time

import pytest

from banhammer.messages import SourceDownloadError
from banhammer.messages.hub_deadline import call_within


def test_the_result_of_a_call_that_finishes_in_time_is_returned() -> None:
    assert call_within(5, lambda: 42, "the call") == 42


def test_an_error_of_the_call_is_re_raised_unchanged() -> None:
    def failing() -> int:
        message = "boom"
        raise OSError(message)

    with pytest.raises(OSError, match="boom"):
        call_within(5, failing, "the call")


def test_a_timeout_error_of_the_call_is_not_mistaken_for_the_deadline() -> None:
    def timing_out() -> int:
        raise TimeoutError

    with pytest.raises(TimeoutError):
        call_within(5, timing_out, "the call")


def test_a_call_that_stalls_fails_at_the_deadline() -> None:
    release = threading.Event()
    started = time.monotonic()
    with pytest.raises(SourceDownloadError, match=r"the stall did not finish within 0\.2 s"):
        call_within(0.2, release.wait, "the stall")
    assert time.monotonic() - started < 5
    release.set()


def test_a_base_exception_of_the_call_reaches_the_caller_at_once_not_after_the_limit() -> None:
    def interrupted() -> int:
        raise KeyboardInterrupt

    started = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        call_within(30, interrupted, "the call")
    assert time.monotonic() - started < 5
