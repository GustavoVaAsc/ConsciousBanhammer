"""By-hand tool `evaluation_synthetic`: a synthetic study for the `evaluation_report` stage.

Functional module: entry point, run as `python -m banhammer.stages.evaluation_synthetic`. It is
not a DVC stage and never will be: it makes made-up predictions so that the report can be run end
to end before real ones exist. It reads the `evaluation` and `evaluation_synthetic` sections of
`params.yaml`, and writes a directory (`evaluation_synthetic.output_dir`) with the predictions,
the sampling table, the two side tables and a `params.yaml`, from which
`python -m banhammer.stages.evaluation_report` is run with that directory as working directory.
"""

from banhammer.core.seeding import Seeder
from banhammer.core.settings import StageParams
from banhammer.core.stage_runtime import start_stage
from banhammer.evaluation import (
    SYNTHETIC_STREAM,
    EvaluationSettings,
    SyntheticPredictions,
    SyntheticSettings,
    SyntheticWriter,
)
from banhammer.pairing import RULESET_PARTITIONS_FILE_NAME
from banhammer.rules import CANONICAL_CLUSTERS_FILE_NAME


class Params(StageParams):
    """The `params.yaml` sections `evaluation_synthetic` reads."""

    evaluation: EvaluationSettings
    evaluation_synthetic: SyntheticSettings


def main() -> None:
    """Write the synthetic study with the `params.yaml` of the working directory."""
    params = start_stage(Params)
    settings = params.evaluation_synthetic
    data = SyntheticPredictions(
        settings, Seeder(settings.seed).numpy_generator(SYNTHETIC_STREAM)
    ).generate()
    writer = SyntheticWriter(settings.output_dir)
    writer.write_study(data)
    writer.write_side_tables(data, CANONICAL_CLUSTERS_FILE_NAME, RULESET_PARTITIONS_FILE_NAME)
    writer.write_params(params.evaluation, settings.seed, tuple(data.predictions))


if __name__ == "__main__":
    main()
