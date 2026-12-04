"""DVC stage `enrichment_build`: add the mined and external messages and their pairs (D44).

Functional module: entry point of a DVC stage, run as `python -m banhammer.stages.enrichment_build`.

The frozen pool (the messages, the folds and the 8,400 pairs of `pairs_build`) is read as it is and
comes first in every output. The new messages are dealt into the room the frozen folds leave and
paired from streams of their own; `pair_sampling.parquet` gives every pair its source and its
inclusion probability. No judge is needed.
"""

from banhammer.core.settings import SeedSettings, StageParams
from banhammer.core.stage_runtime import seed_and_select_device, start_stage
from banhammer.embeddings import EmbedderSettings, SentenceTransformerEmbedder
from banhammer.labeling import CommandClass, CommandStore
from banhammer.messages import (
    DuplicateGrouper,
    EnrichedPoolBuilder,
    ExternalLocationSettings,
    LanguageFilter,
    LinguaLanguageDetector,
    MiningLocationSettings,
    PoolEnrichmentSettings,
)
from banhammer.pairing import (
    EnrichmentBuilder,
    EnrichmentBuildSettings,
    EnrichmentBuildStage,
    EnrichmentSources,
    EnrichmentStore,
    MessageExclusions,
    PairingBuildSettings,
)


class Params(StageParams):
    """The `params.yaml` sections `enrichment_build` reads."""

    core: SeedSettings
    embedder: EmbedderSettings
    messages: PoolEnrichmentSettings
    mining: MiningLocationSettings
    pairing: PairingBuildSettings
    enrichment: EnrichmentBuildSettings
    external: ExternalLocationSettings


def main() -> None:
    """Run the stage with the `params.yaml` of the working directory."""
    params = start_stage(Params)
    device = seed_and_select_device(params.core)
    embedder = SentenceTransformerEmbedder.from_hub(params.embedder, device)
    language = params.messages.language
    pool_builder = EnrichedPoolBuilder(
        LanguageFilter(LinguaLanguageDetector(language.detector_languages), language),
        DuplicateGrouper.assemble(params.messages.dedup, embedder, device),
    )
    EnrichmentBuildStage(
        EnrichmentSources(
            params.messages.output_dir,
            params.pairing.output_dir,
            params.mining.output_dir,
            params.external.output_dir,
        ),
        pool_builder,
        MessageExclusions.from_labels(
            CommandStore(params.enrichment.commands_dir).read_classes(), CommandClass.COMMAND_ONLY
        ),
        EnrichmentBuilder(
            params.enrichment,
            params.pairing,
            params.pairing.placement_tolerance,
            params.core.seed,
        ),
        EnrichmentStore(params.enrichment.output_dir),
    ).run()


if __name__ == "__main__":
    main()
