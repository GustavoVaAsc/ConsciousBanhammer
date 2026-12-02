"""DVC stage `pairs_build`: pair messages with rulesets and assign the test partition and folds.

Functional module: entry point of a DVC stage, run as `python -m banhammer.stages.pairs_build`.
"""

from banhammer.core.seeding import Seeder
from banhammer.core.settings import SeedSettings, StageParams
from banhammer.core.stage_runtime import start_stage
from banhammer.labeling import CommandClass, CommandStore, LabelingLocationSettings
from banhammer.messages import MessagesLocationSettings
from banhammer.pairing import (
    MessageExclusions,
    PairBuilder,
    PairBuildStage,
    PairingBuildSettings,
    PairingSources,
    PairingStore,
)
from banhammer.rules import RulesLocationSettings


class Params(StageParams):
    """The `params.yaml` sections `pairs_build` reads."""

    core: SeedSettings
    labeling: LabelingLocationSettings
    messages: MessagesLocationSettings
    pairing: PairingBuildSettings
    rules: RulesLocationSettings


def main() -> None:
    """Run the stage with the `params.yaml` of the working directory."""
    params = start_stage(Params)
    Seeder(params.core.seed).seed_everything()
    PairBuildStage(
        PairingSources(params.messages.output_dir, params.rules.output_dir),
        MessageExclusions.from_labels(
            CommandStore(params.labeling.output_dir).read_classes(), CommandClass.COMMAND_ONLY
        ),
        PairBuilder(params.pairing, params.core.seed),
        PairingStore(params.pairing.output_dir),
    ).run()


if __name__ == "__main__":
    main()
