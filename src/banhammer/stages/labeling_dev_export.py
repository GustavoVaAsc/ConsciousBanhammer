"""DVC stage `labeling_dev_export`: the pairs the owner labels to tune the hit detector (D43).

Functional module: entry point of a DVC stage, run as the stage module of the same name.
"""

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
    Stage1LocationSettings,
    Stage1Store,
    with_stripped_commands,
)
from banhammer.messages import MessagesLocationSettings, MessageStore, MinorSexualGuard
from banhammer.pairing import PairingLocationSettings, PairingStore
from banhammer.rules import RulesLocationSettings, RulesStore

MESSAGE_COLUMNS = ("message_id", "text")
LABEL_COLUMNS = ("pair_id", "verdict", "hit_rules")


class Params(StageParams):
    """The `params.yaml` sections `labeling_dev_export` reads."""

    core: SeedSettings
    stage1: Stage1LocationSettings
    labeling: LabelingLocationSettings
    pilot: PilotDirectorySettings
    dev_export: DevExportSettings
    messages: MessagesLocationSettings
    pairing: PairingLocationSettings
    rules: RulesLocationSettings


def main() -> None:
    """Run the stage with the `params.yaml` of the working directory."""
    params = start_stage(Params)
    seeder = Seeder(params.core.seed)
    seeder.seed_everything()
    stage = DevExportStage(
        DevSampler(params.dev_export.size, params.core.seed),
        PilotStore(params.pilot.review_dir, params.stage1.output_dir),
        PilotItemBuilder(RulesStore(params.rules.output_dir).read_corpus()),
        DevDrawFile(params.dev_export.draw_dir),
        MinorPairScreen(MinorSexualGuard()),
    )
    labels = Stage1Store(params.stage1.output_dir).read_labels().select(LABEL_COLUMNS)
    messages = MessageStore(params.messages.output_dir).read_messages()
    texts = CommandStore(params.labeling.output_dir).read_texts()
    stage.run(
        labels,
        PairingStore(params.pairing.output_dir).read_pairs(),
        with_stripped_commands(messages.select(MESSAGE_COLUMNS).collect(), texts),
    )


if __name__ == "__main__":
    main()
