"""DVC stage `enrichment_mine`: mine the raw Discord messages for rare positives (D44).

Functional module: entry point of a DVC stage, run as `python -m banhammer.stages.enrichment_mine`.

The stage scores the human messages of the raw pool with the six signals, tiers them and draws
each tier at random outside the frozen pool. It needs no judge: the mined messages pass the bot
command filter in the stage `enrichment_commands` that follows. A run refuses while the toxicity
model or a HurtLex file is still the all-zero placeholder in `params.yaml`.
"""

from contextlib import closing

from banhammer.core.seeding import Seeder
from banhammer.core.settings import SeedSettings, StageParams
from banhammer.core.stage_runtime import seed_and_select_device, start_stage
from banhammer.embeddings import EmbedderSettings, ExactNeighbourSearch, SentenceTransformerEmbedder
from banhammer.messages import (
    MINING_SELECTION_STREAM,
    LanguageFilter,
    LexiconLoader,
    LexiconSignal,
    LinguaLanguageDetector,
    MessageMiner,
    MessageStore,
    MiningDesign,
    MiningPoolSettings,
    MiningProvenance,
    MiningSettings,
    MiningStage,
    MiningStore,
    NeighbourSignal,
    PatternSignal,
    ScamDomainLoader,
    ScamSignal,
    ScreeningSettings,
    SeedEmbedder,
    SeedIdReader,
    TextScreen,
    TierRule,
    ToxicitySignal,
    TransformersToxicityScorer,
    mining_run_fingerprint,
)

POOL_COLUMNS = ("message_id", "text")


class Params(StageParams):
    """The `params.yaml` sections `enrichment_mine` reads."""

    core: SeedSettings
    embedder: EmbedderSettings
    messages: MiningPoolSettings
    mining: MiningSettings
    screening: ScreeningSettings


def main() -> None:
    """Run the stage with the `params.yaml` of the working directory."""
    params = start_stage(Params)
    settings = params.mining
    device = seed_and_select_device(params.core)
    seeder = Seeder(params.core.seed)
    embedder = SentenceTransformerEmbedder.from_hub(params.embedder, device)
    store = MessageStore(params.messages.output_dir)
    pool = store.read_messages().select(POOL_COLUMNS).collect()
    seed_ids = SeedIdReader(settings.neighbours.seeds_file).read()
    seeds = SeedEmbedder(embedder).embed(seed_ids, pool)
    lexicon = LexiconLoader(settings.lexicon).load()
    domains = ScamDomainLoader(settings.scam).load()
    search = ExactNeighbourSearch(
        k=settings.neighbours.k,
        chunk_size=settings.neighbours.chunk_size,
        device=device,
        min_score=settings.tiers.neighbour_min_cosine,
    )
    language = params.messages.language
    screen = TextScreen(
        params.screening.workers,
        [
            LexiconSignal(lexicon),
            PatternSignal.threats(),
            PatternSignal.personal_data(),
            ScamSignal(domains.confirmed, domains.suspicious),
        ],
    )
    miner = MessageMiner(
        [
            ToxicitySignal(TransformersToxicityScorer.from_hub(settings.toxicity, device)),
            NeighbourSignal(embedder, seeds, search),
        ],
        screen,
        TierRule(settings.tiers),
        LanguageFilter(LinguaLanguageDetector(language.detector_languages), language),
    )
    strata = params.messages.sampling.strata
    fingerprint = mining_run_fingerprint(
        settings, language, strata, params.embedder.revision, store.input_identity()
    )
    stage = MiningStage(
        miner,
        MiningDesign(settings.tiers, seeder.numpy_generator(MINING_SELECTION_STREAM)),
        MiningStore(settings.output_dir),
        MiningProvenance(
            params.core.seed,
            settings.toxicity,
            settings.tiers,
            len(lexicon),
            len(domains),
            len(seed_ids),
            fingerprint,
        ),
    )
    with closing(screen):
        stage.run(store.read_raw(), pool["message_id"], strata, settings.chunk_rows)


if __name__ == "__main__":
    main()
