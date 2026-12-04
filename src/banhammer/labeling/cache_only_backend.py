"""A judge backend that makes no call, so a step served by the call cache cannot pay or ask."""

from banhammer.labeling.errors import CacheMissError
from banhammer.labeling.records import JudgeCompletion, JudgeRequest


class CacheOnlyBackend:
    """Stands in for a judge when every answer must come from the call cache of a past run.

    The judge client reaches its backend only on a cache miss, and checks its readiness first, so
    the first miss stops the run in `ensure_ready` with `CacheMissError`, naming the cache and the
    step that fills it. Nothing is sent anywhere, and nothing is ever stored by this backend.
    """

    def __init__(self, cache_name: str, fills_it: str) -> None:
        """Take the file name of the cache and the command that fills it, for the error message."""
        self._message = (
            f"a call is not in the call cache {cache_name}, and this step never calls a judge: "
            f"{fills_it}"
        )

    def ensure_ready(self) -> None:
        """Never ready: every call that reaches the backend is a cache miss.

        Raises:
            CacheMissError: Always, with the cache and what fills it.
        """
        raise CacheMissError(self._message)

    # D6: the JudgeBackend protocol fixes this signature, and this backend never reads the request
    def complete(self, request: JudgeRequest) -> JudgeCompletion:  # noqa: ARG002
        """Never answers.

        Raises:
            CacheMissError: Always, with the cache and what fills it.
        """
        raise CacheMissError(self._message)
