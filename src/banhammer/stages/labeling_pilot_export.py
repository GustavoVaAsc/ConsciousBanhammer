"""DVC stage `labeling_pilot_export`: the pilot items for the annotator, drawn by Stage-1 verdict.

Functional module: entry point of a DVC stage, run as the stage module of the same name.

It reads the enriched pool (D44) and its `pair_sampling.parquet`, whose source and inclusion
probability of each exported pair go to the hidden key, never to the item the annotator sees.
"""

from contextlib import closing

from banhammer.core.seeding import Seeder
from banhammer.core.settings import SeedSettings, StageParams
from banhammer.core.stage_runtime import start_stage
from banhammer.labeling import (
    PILOT_SAMPLE_STREAM,
    CommandStore,
    LabelingLocationSettings,
    MinorPairScreen,
    PilotExportStage,
    PilotItemBuilder,
    PilotSampler,
    PilotSettings,
    PilotStore,
    PoolMessages,
    Stage1LocationSettings,
    Stage1Store,
)
from banhammer.messages import MessageStore, ScreeningSettings, TextScreen
from banhammer.pairing import EnrichmentPoolSettings, EnrichmentStore, PairingStore
from banhammer.rules import RulesLocationSettings, RulesStore

LABEL_COLUMNS = ("pair_id", "verdict")


class Params(StageParams):
    """The `params.yaml` sections `labeling_pilot_export` reads."""

    core: SeedSettings
    stage1: Stage1LocationSettings
    labeling: LabelingLocationSettings
    pilot: PilotSettings
    enrichment: EnrichmentPoolSettings
    rules: RulesLocationSettings
    screening: ScreeningSettings


def main() -> None:
    """Run the stage with the `params.yaml` of the working directory."""
    params = start_stage(Params)
    seeder = Seeder(params.core.seed)
    seeder.seed_everything()
    screen = TextScreen(params.screening.workers)
    stage = PilotExportStage(
        PilotSampler(params.pilot, seeder.numpy_generator(PILOT_SAMPLE_STREAM)),
        PilotStore(params.pilot.review_dir, params.stage1.output_dir),
        PilotItemBuilder(RulesStore(params.rules.output_dir).read_corpus()),
        MinorPairScreen(screen),
        require_dev_draw=params.pilot.require_dev_draw,
    )
    labels = Stage1Store(params.stage1.output_dir).read_labels().select(LABEL_COLUMNS)
    enriched = params.enrichment
    messages = PoolMessages(
        MessageStore(enriched.output_dir),
        CommandStore(params.labeling.output_dir),
        CommandStore(enriched.commands_dir),
    )
    with closing(screen):
        stage.run(
            labels,
            PairingStore(enriched.output_dir).read_pairs(),
            messages.read(),
            EnrichmentStore(enriched.output_dir).read_pair_sampling(),
        )


if __name__ == "__main__":
    main()
