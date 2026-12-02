"""DVC stage `split_invariants`: run the split invariant suite on the pairing artifacts (D28).

Functional module: entry point of a DVC stage, run as
`python -m banhammer.stages.split_invariants`.

The suite is `tests/stages/test_split_invariants.py`. It reads the artifacts and the command flags
from the directories of this stage's `Params`, so `dvc.yaml` declares those keys, and it fails the
stage, and every stage that depends on its report, when any invariant is broken.
"""

from pathlib import Path

from banhammer.core.settings import StageParams
from banhammer.core.stage_runtime import start_stage
from banhammer.labeling import LabelingLocationSettings
from banhammer.messages import MessagesLocationSettings
from banhammer.pairing import (
    INVARIANTS_REPORT_FILE_NAME,
    SPLIT_INVARIANT_SUITE,
    InvariantSettings,
    InvariantStage,
)
from banhammer.rules import RulesLocationSettings


class Params(StageParams):
    """The `params.yaml` sections the split invariant suite reads."""

    labeling: LabelingLocationSettings
    messages: MessagesLocationSettings
    pairing: InvariantSettings
    rules: RulesLocationSettings


def main() -> None:
    """Run the suite with the `params.yaml` of the working directory."""
    params = start_stage(Params)
    InvariantStage(
        Path(SPLIT_INVARIANT_SUITE), params.pairing.output_dir / INVARIANTS_REPORT_FILE_NAME
    ).run()


if __name__ == "__main__":
    main()
