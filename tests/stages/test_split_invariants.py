from pathlib import Path

import pytest

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.labeling import CommandClass, CommandStore
from banhammer.pairing import (
    Invariant,
    MessageExclusions,
    PairingArtifacts,
    PairingSources,
    PairingStore,
    SplitInvariantChecker,
)
from banhammer.stages import split_invariants
from invariant_artifacts import missing_artifacts


@pytest.fixture(scope="module")
def params() -> split_invariants.Params:
    return split_invariants.Params.load(Path(PARAMS_FILE_NAME))


@pytest.fixture(scope="module")
def artifacts(params: split_invariants.Params) -> PairingArtifacts:
    if missing := missing_artifacts(params):
        pytest.skip(f"artifacts missing, run `dvc repro split_invariants`: {missing}")
    return PairingArtifacts.load(
        PairingStore(params.pairing.output_dir),
        PairingSources(params.messages.output_dir, params.rules.output_dir),
        MessageExclusions.from_labels(
            CommandStore(params.labeling.output_dir).read_classes(), CommandClass.COMMAND_ONLY
        ),
    )


def test_the_artifacts_match_their_schemas_and_are_not_empty(artifacts: PairingArtifacts) -> None:
    assert artifacts.pairs.height > 0
    assert artifacts.ruleset_partitions.height > 0
    assert artifacts.message_partitions.height > 0


@pytest.mark.parametrize("invariant", list(Invariant))
def test_the_split_invariant_holds(
    invariant: Invariant, artifacts: PairingArtifacts, params: split_invariants.Params
) -> None:
    checker = SplitInvariantChecker(artifacts, params.pairing)
    assert checker.violations(invariant) == ()
