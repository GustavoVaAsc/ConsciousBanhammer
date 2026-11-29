"""Stage "ingest": stream the source messages into the raw messages and the ingest report."""

import logging
from collections.abc import Sequence

from banhammer.messages.manifest import IngestReport
from banhammer.messages.server_selection import SelectedServer
from banhammer.messages.source_adapter import SourceAdapter
from banhammer.messages.store import MessageStore

logger = logging.getLogger(__name__)


class IngestStage:
    """Writes `raw_messages.parquet` and `ingest_report.json` from a source adapter."""

    def __init__(
        self,
        adapter: SourceAdapter,
        store: MessageStore,
        servers: Sequence[SelectedServer],
        license_tag: str,
    ) -> None:
        """Read the messages from `adapter` and write them with `store`.

        `servers` are the server files the adapter reads and `license_tag` the licence of the
        source; the report records both as provenance.
        """
        self._adapter = adapter
        self._store = store
        self._servers = tuple(servers)
        self._license = license_tag

    def run(self) -> int:
        """Stream the messages of the adapter into the store, with the ingest report.

        Returns:
            The number of raw messages written.

        Raises:
            SourceFormatError: A timestamp cannot be parsed (raised before any write).
        """
        report = IngestReport.model_validate(
            self._adapter.report().model_dump()
            | {"servers": self._servers, "license": self._license}
        )
        self._store.write_raw(self._adapter.scan())
        self._store.write_ingest_report(report)
        logger.info(
            "ingested %d raw messages from %d server file(s), dropped %d oversize and "
            "%d cut short, replaced %d mention(s)",
            report.rows,
            len(report.servers),
            report.dropped_oversize,
            report.dropped_truncated,
            sum(report.mentions_replaced.values()),
        )
        return report.rows
