"""DVC stage `training_data_build`: the training examples of every fold, from pairs and labels.

Functional module: entry point of a DVC stage, run as the stage module of the same name.
"""

from banhammer.core.settings import StageParams
from banhammer.core.stage_runtime import start_stage
from banhammer.labeling import (
    DevDrawLocationSettings,
    LabelingLocationSettings,
    MinorPairScreen,
    StepBLabellingLocationSettings,
    SyntheticCheckLocationSettings,
)
from banhammer.messages import MinorSexualGuard
from banhammer.models import TrainingDataStore, TrainingLocationSettings
from banhammer.pairing import EnrichmentPoolSettings
from banhammer.rules import RulesLocationSettings
from banhammer.training_data import (
    SourceLocations,
    TrainingDataBuilder,
    TrainingDataSettings,
    TrainingDataSources,
    TrainingDataStage,
)


class Params(StageParams):
    """The `params.yaml` sections `training_data_build` reads: only where things are."""

    dev_export: DevDrawLocationSettings
    enrichment: EnrichmentPoolSettings
    labeling: LabelingLocationSettings
    rules: RulesLocationSettings
    stepb_labelling: StepBLabellingLocationSettings
    synthetic_check: SyntheticCheckLocationSettings
    training_data: TrainingDataSettings
    training: TrainingLocationSettings


def main() -> None:
    """Run the stage with the `params.yaml` of the working directory.

    The label of a pair is the owner's if there is one (the dev labels), else the lead model's
    of `labeling_stepb`; a pair with neither is left out and counted. The synthetic examples
    that `labeling_synthetic_check` kept are added as training rows, each with the label it was
    written for and its parent if it has one. The training rows of the messages of the owner's
    dev draw are left out. The stage is deterministic, so it draws no random number and takes no
    seed. Pairs the minors guard flags are left out of every fold, and the stage stops when too
    many pairs are unlabelled (`training_data.max_unlabelled_fraction`).
    """
    params = start_stage(Params)
    TrainingDataStage(
        TrainingDataSources(
            SourceLocations(
                enriched_dir=params.enrichment.output_dir,
                frozen_commands_dir=params.labeling.output_dir,
                mined_commands_dir=params.enrichment.commands_dir,
                rules_dir=params.rules.output_dir,
                stepb_dir=params.stepb_labelling.output_dir,
                synthetic_dir=params.synthetic_check.output_dir,
                draw_dir=params.dev_export.draw_dir,
            )
        ),
        TrainingDataBuilder(params.training_data, MinorPairScreen(MinorSexualGuard())),
        TrainingDataStore(),
        params.training.data_dir,
    ).run()


if __name__ == "__main__":
    main()
