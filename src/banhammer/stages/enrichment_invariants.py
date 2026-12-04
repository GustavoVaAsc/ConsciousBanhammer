"""DVC stage `enrichment_invariants`: run the split invariant suite on the enriched pool (D44).

Functional module: entry point of a DVC stage, run as
`python -m banhammer.stages.enrichment_invariants`.

The suite is `tests/stages/test_enrichment_invariants.py`. It holds the enriched pairs to the same
invariants as the frozen ones (D28, D42), with the quotas of the frozen and the enriched plan added
up, and fails the stage, and every stage that depends on its report, when one is broken.
"""

from pathlib import Path

from banhammer.core.settings import StageParams
from banhammer.core.stage_runtime import start_stage
from banhammer.labeling import LabelingLocationSettings
from banhammer.messages import MessagesLocationSettings
from banhammer.pairing import (
    ENRICHMENT_INVARIANT_SUITE,
    ENRICHMENT_INVARIANTS_REPORT_FILE_NAME,
    EnrichmentInvariantSettings,
    InvariantSettings,
    InvariantStage,
)
from banhammer.rules import RulesLocationSettings


class Params(StageParams):
    """The `params.yaml` sections the enriched invariant suite reads."""

    labeling: LabelingLocationSettings
    messages: MessagesLocationSettings
    pairing: InvariantSettings
    rules: RulesLocationSettings
    enrichment: EnrichmentInvariantSettings


def main() -> None:
    """Run the suite with the `params.yaml` of the working directory."""
    params = start_stage(Params)
    InvariantStage(
        Path(ENRICHMENT_INVARIANT_SUITE),
        params.enrichment.output_dir / ENRICHMENT_INVARIANTS_REPORT_FILE_NAME,
    ).run()


if __name__ == "__main__":
    main()
