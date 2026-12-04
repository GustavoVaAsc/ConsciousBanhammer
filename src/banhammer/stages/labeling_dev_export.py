"""DVC stage `labeling_dev_export`: the pairs the owner labels to tune the hit detector (D43).

Functional module: entry point of a DVC stage, run as the stage module of the same name.

It reads the enriched pool (D44). The frozen draw is all frozen pairs, which the pool still
holds, so a rerun keeps them and draws only a shortfall.
"""

from contextlib import closing

from banhammer.core.seeding import Seeder
from banhammer.core.settings import SeedSettings, StageParams
from banhammer.core.stage_runtime import start_stage
from banhammer.labeling import (
    CommandStore,
    DevDrawFile,
    DevExportSettings,
    DevExportStage,
    DevSampler,
    LabelingLocationSettings,
    MinorPairScreen,
    PilotDirectorySettings,
    PilotItemBuilder,
    PilotStore,
    PoolMessages,
    Stage1LocationSettings,
    Stage1Store,
)
from banhammer.messages import MessageStore, ScreeningSettings, TextScreen
from banhammer.pairing import EnrichmentPoolSettings, PairingStore
from banhammer.rules import RulesLocationSettings, RulesStore

LABEL_COLUMNS = ("pair_id", "verdict", "hit_rules")


class Params(StageParams):
    """The `params.yaml` sections `labeling_dev_export` reads."""

    core: SeedSettings
    stage1: Stage1LocationSettings
    labeling: LabelingLocationSettings
    pilot: PilotDirectorySettings
    dev_export: DevExportSettings
    enrichment: EnrichmentPoolSettings
    rules: RulesLocationSettings
    screening: ScreeningSettings


def main() -> None:
    """Run the stage with the `params.yaml` of the working directory."""
    params = start_stage(Params)
    seeder = Seeder(params.core.seed)
    seeder.seed_everything()
    screen = TextScreen(params.screening.workers)
    stage = DevExportStage(
        DevSampler(params.dev_export.size, params.core.seed),
        PilotStore(params.pilot.review_dir, params.stage1.output_dir),
        PilotItemBuilder(RulesStore(params.rules.output_dir).read_corpus()),
        DevDrawFile(params.dev_export.draw_dir),
        MinorPairScreen(screen),
    )
    labels = Stage1Store(params.stage1.output_dir).read_labels().select(LABEL_COLUMNS)
    enriched = params.enrichment
    messages = PoolMessages(
        MessageStore(enriched.output_dir),
        CommandStore(params.labeling.output_dir),
        CommandStore(enriched.commands_dir),
    )
    with closing(screen):
        stage.run(labels, PairingStore(enriched.output_dir).read_pairs(), messages.read())


if __name__ == "__main__":
    main()
