"""Stage "pairs_build": build the pairs with folds and roles from the rules and messages."""

import logging

from banhammer.pairing.exclusions import MessageExclusions
from banhammer.pairing.pair_builder import PairBuilder
from banhammer.pairing.sources import PairingSources
from banhammer.pairing.store import PairingStore

logger = logging.getLogger(__name__)


class PairBuildStage:
    """Writes the pairs, the ruleset and message folds and the manifest."""

    def __init__(
        self,
        sources: PairingSources,
        exclusions: MessageExclusions,
        builder: PairBuilder,
        store: PairingStore,
    ) -> None:
        """Read the S1 and S2 artifacts from `sources`, build with `builder`, write to `store`.

        The messages in `exclusions` are never paired.
        """
        self._sources = sources
        self._exclusions = exclusions
        self._builder = builder
        self._store = store

    def run(self) -> int:
        """Build the pairs boundary and write it.

        Returns:
            The number of rows of the pairs: each pair has one in every fold.
        """
        build = self._builder.build(self._sources.read(), self._exclusions)
        self._store.write(build)
        counts = build.manifest.counts
        logger.info(
            "built %d pair rows over %d rulesets in %d folds",
            build.pairs.height,
            build.ruleset_partitions.height,
            len(counts.rulesets_per_fold),
        )
        logger.info("excluded %d command_only messages", sum(counts.left_out_command_only.values()))
        return build.pairs.height
