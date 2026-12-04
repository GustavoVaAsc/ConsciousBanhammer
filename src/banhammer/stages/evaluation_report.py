"""Entry point `evaluation_report`: the S7 report of the models' per-fold test predictions.

Functional module: entry point of a stage, run as `python -m banhammer.stages.evaluation_report`.
It is not in `dvc.yaml` yet, because its inputs (the per-fold predictions of S5) do not exist;
`src/banhammer/evaluation/README.md` ("The evaluation report") gives the entry to add.
"""

from banhammer.core.seeding import Seeder
from banhammer.core.settings import SeedSettings, StageParams
from banhammer.core.stage_runtime import start_stage
from banhammer.evaluation import (
    REPORT_STREAM,
    ClusterBootstrap,
    EvaluationReportSettings,
    EvaluationRunner,
    EvaluationSettings,
    FoldColumn,
    MetricSuite,
    NoveltyLabeller,
    PredictionStore,
    ReportStage,
    SliceEvaluator,
)
from banhammer.pairing import PairingLocationSettings, PairingStore
from banhammer.rules import RulesLocationSettings, RulesStore


class Params(StageParams):
    """The `params.yaml` sections `evaluation_report` reads."""

    core: SeedSettings
    rules: RulesLocationSettings
    pairing: PairingLocationSettings
    evaluation: EvaluationSettings
    evaluation_report: EvaluationReportSettings


def main() -> None:
    """Run the stage with the `params.yaml` of the working directory."""
    params = start_stage(Params)
    settings = params.evaluation
    partitions = PairingStore(params.pairing.output_dir).read_ruleset_partitions()
    labeller = NoveltyLabeller(
        RulesStore(params.rules.output_dir).read_canonical_clusters(), partitions
    )
    bootstrap = ClusterBootstrap(settings, MetricSuite(settings.calibration_bins))
    report = params.evaluation_report
    ReportStage(
        EvaluationRunner(settings, labeller, SliceEvaluator(settings, bootstrap)),
        PredictionStore(report.predictions_dir, report.sampling_dir),
        report,
    ).run(
        partitions[FoldColumn.FOLD].unique().sort().to_list(),
        Seeder(params.core.seed).numpy_generator(REPORT_STREAM),
    )


if __name__ == "__main__":
    main()
