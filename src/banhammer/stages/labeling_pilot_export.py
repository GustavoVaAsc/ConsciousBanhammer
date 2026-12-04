"""DVC stage `labeling_pilot_export`: the pilot items for the annotator, drawn by Stage-1 verdict.

Functional module: entry point of a DVC stage, run as the stage module of the same name.
"""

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
    Stage1LocationSettings,
    Stage1Store,
    with_stripped_commands,
)
from banhammer.messages import MessagesLocationSettings, MessageStore, MinorSexualGuard
from banhammer.pairing import PairingLocationSettings, PairingStore
from banhammer.rules import RulesLocationSettings, RulesStore

MESSAGE_COLUMNS = ("message_id", "text")
LABEL_COLUMNS = ("pair_id", "verdict")


class Params(StageParams):
    """The `params.yaml` sections `labeling_pilot_export` reads."""

    core: SeedSettings
    stage1: Stage1LocationSettings
    labeling: LabelingLocationSettings
    pilot: PilotSettings
    messages: MessagesLocationSettings
    pairing: PairingLocationSettings
    rules: RulesLocationSettings


def main() -> None:
    """Run the stage with the `params.yaml` of the working directory."""
    params = start_stage(Params)
    seeder = Seeder(params.core.seed)
    seeder.seed_everything()
    stage = PilotExportStage(
        PilotSampler(params.pilot, seeder.numpy_generator(PILOT_SAMPLE_STREAM)),
        PilotStore(params.pilot.review_dir, params.stage1.output_dir),
        PilotItemBuilder(RulesStore(params.rules.output_dir).read_corpus()),
        MinorPairScreen(MinorSexualGuard()),
        require_dev_draw=params.pilot.require_dev_draw,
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
