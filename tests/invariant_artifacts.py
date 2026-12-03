from pathlib import Path

from banhammer.labeling import COMMAND_FLAGS_FILE_NAME
from banhammer.messages import MESSAGES_FILE_NAME
from banhammer.pairing import (
    MESSAGE_PARTITIONS_FILE_NAME,
    PAIRS_FILE_NAME,
    PAIRS_MANIFEST_FILE_NAME,
    RULESET_PARTITIONS_FILE_NAME,
)
from banhammer.rules import CANONICAL_CLUSTERS_FILE_NAME, RULESETS_FILE_NAME
from banhammer.stages import split_invariants


def expected_artifacts(params: split_invariants.Params) -> list[Path]:
    expected = [
        params.pairing.output_dir / name
        for name in (
            PAIRS_FILE_NAME,
            RULESET_PARTITIONS_FILE_NAME,
            MESSAGE_PARTITIONS_FILE_NAME,
            PAIRS_MANIFEST_FILE_NAME,
        )
    ]
    expected += [
        params.messages.output_dir / MESSAGES_FILE_NAME,
        params.rules.output_dir / RULESETS_FILE_NAME,
        params.rules.output_dir / CANONICAL_CLUSTERS_FILE_NAME,
        params.labeling.output_dir / COMMAND_FLAGS_FILE_NAME,
    ]
    return expected


def missing_artifacts(params: split_invariants.Params) -> list[Path]:
    return [path for path in expected_artifacts(params) if not path.exists()]
