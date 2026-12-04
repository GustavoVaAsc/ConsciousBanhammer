"""Stage "enrichment_build": add the mined and external messages and their pairs (D44)."""

import logging

from banhammer.messages import EnrichedPoolBuilder, MinorSexualGuard
from banhammer.pairing.constants import Column
from banhammer.pairing.enrichment_builder import EnrichmentBuilder, EnrichmentInputs
from banhammer.pairing.enrichment_records import EnrichmentManifest
from banhammer.pairing.enrichment_sources import EnrichmentSources
from banhammer.pairing.enrichment_store import EnrichmentStore
from banhammer.pairing.exclusions import MessageExclusions

logger = logging.getLogger(__name__)


class EnrichmentBuildStage:
    """Writes the enriched pool: the frozen artifacts first and unchanged, the new rows after."""

    def __init__(
        self,
        sources: EnrichmentSources,
        pool_builder: EnrichedPoolBuilder,
        mined_flags: MessageExclusions,
        builder: EnrichmentBuilder,
        store: EnrichmentStore,
    ) -> None:
        """Read from `sources`, make the new rows with `pool_builder`, build and write.

        `mined_flags` are the command flags of the mined messages: the ones it excludes are
        dropped. External messages are not filtered (D44).
        """
        self._sources = sources
        self._pool_builder = pool_builder
        self._mined_flags = mined_flags
        self._builder = builder
        self._store = store

    def run(self) -> EnrichmentManifest:
        """Build the enriched pool and write it.

        Raises:
            ExclusionCoverageError: The flags do not name exactly the mined messages.
            QuotaError: A fold lacks the new messages a ruleset's quota asks for.
        """
        frozen = self._sources.frozen()
        mined = self._sources.mined()
        self._mined_flags.require_covering(mined[Column.MESSAGE_ID])
        new = self._pool_builder.build(
            frozen.messages, mined, self._sources.external(), self._mined_flags.excluded_ids
        )
        build = self._builder.build(
            EnrichmentInputs(
                frozen, new.messages, new.counts, self._sources.raw(), MinorSexualGuard()
            )
        )
        self._store.write(build)
        logger.info("enriched pool written: %s", build.manifest.counts.pairs_per_source)
        return build.manifest
