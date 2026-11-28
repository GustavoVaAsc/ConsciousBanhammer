"""Stage "build": build the messages boundary from the stored raw messages."""

import logging

from banhammer.messages.pool_builder import MessagePoolBuilder
from banhammer.messages.store import MessageStore

logger = logging.getLogger(__name__)


class BuildStage:
    """Writes `messages.parquet`, its manifest and the translation calibration candidates."""

    def __init__(self, store: MessageStore, builder: MessagePoolBuilder) -> None:
        """Read the raw messages from `store`, which also receives the outputs."""
        self._store = store
        self._builder = builder

    def run(self) -> int:
        """Build the messages boundary from the stored raw messages and write it.

        The raw messages are read lazily.

        Returns:
            The number of messages in the boundary.
        """
        result = self._builder.build(self._store.read_raw(), self._store.read_ingest_report())
        self._store.write_messages(result.messages)
        self._store.write_manifest(result.manifest)
        self._store.write_calibration(result.calibration)
        logger.info("built %d messages", result.messages.height)
        return result.messages.height
