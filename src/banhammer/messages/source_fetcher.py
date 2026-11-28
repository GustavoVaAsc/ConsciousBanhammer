"""Download of the selected server files of the source dataset."""

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

from banhammer.messages.constants import MAX_INDEX_BYTES, SERVERS_INDEX_FILE_NAME
from banhammer.messages.errors import SourceDownloadError
from banhammer.messages.server_index import read_server_index
from banhammer.messages.server_selection import SelectedServer, ServerSelector
from banhammer.messages.settings import SourceSettings
from banhammer.messages.source_download import download_source
from banhammer.messages.source_listing import list_file_sizes

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FetchedSource:
    """The servers that were chosen and the local files that were downloaded for them."""

    servers: tuple[SelectedServer, ...]
    files: tuple[Path, ...]


class SourceFetcher:
    """Chooses the server files of the source and downloads only those.

    Three steps, all at the pinned commit: the file sizes (under the listing limit), the server
    index, and the chosen files (one at a time, under the download deadline). Nothing else of the
    dataset reaches the disk.
    """

    def __init__(self, source: SourceSettings, raw_dir: Path, selector: ServerSelector) -> None:
        """Take the source, the download directory and the selector that draws the servers."""
        self._source = source
        self._raw_dir = raw_dir
        self._selector = selector

    def fetch(self) -> FetchedSource:
        """List the file sizes, download the server index, select the servers, and download them.

        One deadline, `source.download_timeout` seconds after the call starts, covers the index
        and every chosen file together, and it also counts the time the listing takes.

        Raises:
            SourceDownloadError: A hub request fails or times out, the index is missing or larger
                than `MAX_INDEX_BYTES` on the hub (checked before it is downloaded), or the
                download passes its deadline.
            SourceFormatError: The server index cannot be read.
            ServerSelectionError: A configured language has no candidate server, or the index
                gives one server two locales.
        """
        source = self._source
        deadline = monotonic() + source.download_timeout
        sizes = list_file_sizes(source)
        _require_a_small_index(sizes)
        (index,) = download_source(source, self._raw_dir, [SERVERS_INDEX_FILE_NAME], deadline)
        servers = self._selector.select(read_server_index(index), sizes)
        files = download_source(
            source, self._raw_dir, [server.file_name for server in servers], deadline
        )
        logger.info(
            "selected %d server file(s), %d bytes", len(servers), sum(s.size_bytes for s in servers)
        )
        return FetchedSource(servers, tuple(files))


def _require_a_small_index(sizes: Mapping[str, int]) -> None:
    size = sizes.get(SERVERS_INDEX_FILE_NAME)
    if size is None or size > MAX_INDEX_BYTES:
        message = f"the server index is missing or larger than {MAX_INDEX_BYTES} bytes on the hub"
        raise SourceDownloadError(message)
