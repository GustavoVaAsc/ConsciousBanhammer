"""Stage "ingest": stream the source messages into the raw messages and the ingest report."""

import logging

from banhammer.messages.source_adapter import SourceAdapter
from banhammer.messages.store import MessageStore

logger = logging.getLogger(__name__)


class IngestStage:
    """Writes `raw_messages.parquet` and `ingest_report.json` from a source adapter."""

    def __init__(self, adapter: SourceAdapter, store: MessageStore) -> None:
        """Read the messages from `adapter` and write them with `store`."""
        self._adapter = adapter
        self._store = store

    def run(self) -> int:
        """Stream the messages of the adapter into the store, with the ingest report.

        Returns:
            The number of raw messages written.

        Raises:
            SourceFormatError: A timestamp or bot flag cannot be parsed (raised before any write).
        """
        report = self._adapter.report()
        self._store.write_raw(self._adapter.scan())
        self._store.write_ingest_report(report)
        logger.info(
            "ingested %d raw messages, dropped %d oversize, replaced %d mention(s)",
            report.rows,
            report.dropped_oversize,
            sum(report.mentions_replaced.values()),
        )
        return report.rows
