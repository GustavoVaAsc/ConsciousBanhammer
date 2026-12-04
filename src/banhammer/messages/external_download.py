"""The download of the files of an external set, checked against the sha256 `params.yaml` pins."""

import logging
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import httpx2

from banhammer.core.atomic_write import atomic_destination
from banhammer.messages.checksum import sha256_of
from banhammer.messages.constants import HASH_CHUNK_BYTES, HTTPS_SCHEME, ExternalSet
from banhammer.messages.errors import ExternalSetError
from banhammer.messages.external_settings import DownloadLimits, ExternalFile

logger = logging.getLogger(__name__)


class ExternalDownloader:
    """Fetches the pinned files of a set over HTTPS into a directory under `raw_dir`.

    A file already there with the pinned sha256 is not fetched again. A download stops at the
    file's `max_bytes` and at the `deadline` of the limits, which bounds all the files of a set
    where the timeout bounds each request: the deadline is checked before each request and on
    each read of the body, and the timeout of a request is cut to the time that is left. A file
    whose sha256 differs from its pin is removed and refused, so nothing unpinned stays on disk.
    The client ignores the proxy and certificate variables of the environment and takes `https`
    URLs only: a request to anything else, a redirect hop included, is refused before it is sent.
    """

    def __init__(
        self,
        raw_dir: Path,
        limits: DownloadLimits,
        transport: httpx2.BaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Download below `raw_dir` within `limits`; `transport` and `clock` are test doubles."""
        self._raw_dir = raw_dir
        self._deadline = limits.deadline
        self._timeout = limits.timeout
        self._clock = clock
        self._client = httpx2.Client(
            timeout=httpx2.Timeout(limits.timeout),
            follow_redirects=True,
            trust_env=False,
            transport=transport,
            event_hooks={"request": [_require_https]},
        )

    def fetch(self, name: ExternalSet, files: Sequence[ExternalFile]) -> tuple[Path, ...]:
        """The local paths of the `files` of set `name`, fetched when they are not there yet.

        Raises:
            ExternalSetError: A request fails, a file exceeds its `max_bytes`, or a file's
                sha256 differs from its pin.
        """
        directory = self._raw_dir / name.value
        directory.mkdir(parents=True, exist_ok=True)
        started = self._clock()
        return tuple(self._fetch_one(directory / file.name, file, started) for file in files)

    def close(self) -> None:
        """Close the HTTP client."""
        self._client.close()

    def _fetch_one(self, path: Path, file: ExternalFile, started: float) -> Path:
        if path.is_file() and sha256_of(path) == file.sha256:
            return path
        with atomic_destination(path) as temporary:
            self._download(file, temporary, started)
            actual = sha256_of(temporary)
            if actual != file.sha256:
                message = f"{file.name}: sha256 is {actual}, but params.yaml pins {file.sha256}"
                raise ExternalSetError(message)
        logger.info("fetched %s (%d bytes)", file.name, path.stat().st_size)
        return path

    def _remaining(self, started: float) -> float:
        remaining = self._deadline - (self._clock() - started)
        if remaining <= 0:
            message = f"the download did not finish within {self._deadline} seconds"
            raise ExternalSetError(message)
        return remaining

    def _download(self, file: ExternalFile, destination: Path, started: float) -> None:
        url = str(file.url)
        timeout = httpx2.Timeout(min(self._timeout, self._remaining(started)))
        try:
            with (
                self._client.stream("GET", url, timeout=timeout) as response,
                destination.open("wb") as handle,
            ):
                response.raise_for_status()
                written = 0
                for chunk in response.iter_bytes(HASH_CHUNK_BYTES):
                    written += len(chunk)
                    if written > file.max_bytes:
                        message = f"{url}: more than the {file.max_bytes} bytes params.yaml allows"
                        raise ExternalSetError(message)
                    self._remaining(started)
                    handle.write(chunk)
        except httpx2.HTTPError as error:
            message = f"{url}: the download failed ({type(error).__name__})"
            raise ExternalSetError(message) from error


def _require_https(request: httpx2.Request) -> None:
    if request.url.scheme != HTTPS_SCHEME:
        message = f"{request.url.host}: a request to a URL that is not {HTTPS_SCHEME} is refused"
        raise ExternalSetError(message)
