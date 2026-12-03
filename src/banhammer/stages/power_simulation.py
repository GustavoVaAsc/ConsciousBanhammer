"""DVC stage `power_simulation`: the power of the claims of proposal 7.7 at the planned study size.

Functional module: entry point of a DVC stage, run as
`python -m banhammer.stages.power_simulation`.
"""

from banhammer.core.seeding import Seeder
from banhammer.core.settings import StageParams
from banhammer.core.stage_runtime import start_stage
from banhammer.evaluation import (
    BootstrapShape,
    ClusterBootstrap,
    ClusteredOutcomes,
    DecisionMetricSuite,
    DesignSimulator,
    PowerAnalysis,
    PowerSettings,
    PowerStage,
    SyntheticStudy,
)


class Params(StageParams):
    """The `params.yaml` sections `power_simulation` reads."""

    evaluation: BootstrapShape
    power: PowerSettings


def main() -> None:
    """Run the stage with the `params.yaml` of the working directory."""
    params = start_stage(Params)
    power = params.power
    simulator = DesignSimulator(
        SyntheticStudy(power.effects, ClusteredOutcomes(power.correlation)),
        ClusterBootstrap(power.bootstrap_settings(params.evaluation), DecisionMetricSuite()),
        power.n_simulations,
        power.target_power,
    )
    analysis = PowerAnalysis(
        power, simulator, Seeder(power.seed), channel_level=params.evaluation.channel_level
    )
    PowerStage(analysis, power.output_dir).run()


if __name__ == "__main__":
    main()
