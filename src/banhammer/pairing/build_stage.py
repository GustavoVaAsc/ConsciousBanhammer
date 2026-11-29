"""Stage "pairs_build": build the pairs with folds from the rules and message artifacts."""

import logging

from banhammer.pairing.pair_builder import PairBuilder
from banhammer.pairing.sources import PairingSources
from banhammer.pairing.store import PairingStore

logger = logging.getLogger(__name__)


class PairBuildStage:
    """Writes the pairs, the ruleset and message partitions and the manifest."""

    def __init__(self, sources: PairingSources, builder: PairBuilder, store: PairingStore) -> None:
        """Read the S1 and S2 artifacts from `sources`, build with `builder`, write to `store`."""
        self._sources = sources
        self._builder = builder
        self._store = store

    def run(self) -> int:
        """Build the pairs boundary and write it.

        Returns:
            The number of pairs.
        """
        build = self._builder.build(self._sources.read())
        self._store.write(build)
        counts = build.manifest.counts
        logger.info(
            "built %d pairs over %d rulesets, held out %s",
            build.pairs.height,
            build.ruleset_partitions.height,
            ", ".join(counts.held_out),
        )
        if counts.holdout_without_new_cluster:
            logger.warning(
                "held-out ruleset(s) without a cluster absent from training: %s",
                ", ".join(counts.holdout_without_new_cluster),
            )
        return build.pairs.height
