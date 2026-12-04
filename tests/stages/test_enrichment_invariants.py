from pathlib import Path

import polars as pl
import pytest

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.labeling import COMMAND_FLAGS_FILE_NAME, CommandClass, CommandStore
from banhammer.messages import MESSAGES_FILE_NAME, MessageStore
from banhammer.pairing import (
    ENRICHMENT_MANIFEST_FILE_NAME,
    MESSAGE_PARTITIONS_FILE_NAME,
    MESSAGE_SOURCES_FILE_NAME,
    PAIR_SAMPLING_FILE_NAME,
    PAIRS_FILE_NAME,
    PAIRS_MANIFEST_FILE_NAME,
    RULESET_PARTITIONS_FILE_NAME,
    EnrichmentExclusions,
    EnrichmentStore,
    FrozenPrefix,
    Invariant,
    MessageExclusions,
    PairingArtifacts,
    PairingSources,
    PairingStore,
    SplitInvariantChecker,
    TableHash,
)
from banhammer.rules import RULESETS_FILE_NAME
from banhammer.stages import enrichment_invariants

ENRICHED_FILES = (
    PAIRS_FILE_NAME,
    RULESET_PARTITIONS_FILE_NAME,
    MESSAGE_PARTITIONS_FILE_NAME,
    PAIRS_MANIFEST_FILE_NAME,
    MESSAGES_FILE_NAME,
    MESSAGE_SOURCES_FILE_NAME,
    PAIR_SAMPLING_FILE_NAME,
    ENRICHMENT_MANIFEST_FILE_NAME,
)


@pytest.fixture(scope="module")
def params() -> enrichment_invariants.Params:
    return enrichment_invariants.Params.load(Path(PARAMS_FILE_NAME))


@pytest.fixture(scope="module")
def artifacts(params: enrichment_invariants.Params) -> PairingArtifacts:
    enriched = params.enrichment.output_dir
    expected = [
        *(enriched / name for name in ENRICHED_FILES),
        params.messages.output_dir / MESSAGES_FILE_NAME,
        *(
            params.pairing.output_dir / name
            for name in (
                PAIRS_FILE_NAME,
                RULESET_PARTITIONS_FILE_NAME,
                MESSAGE_PARTITIONS_FILE_NAME,
            )
        ),
        params.rules.output_dir / RULESETS_FILE_NAME,
        params.labeling.output_dir / COMMAND_FLAGS_FILE_NAME,
        params.enrichment.commands_dir / COMMAND_FLAGS_FILE_NAME,
    ]
    if missing := [path for path in expected if not path.exists()]:
        pytest.skip(f"artifacts missing, run `dvc repro enrichment_invariants`: {missing}")
    frozen = MessageExclusions.from_labels(
        CommandStore(params.labeling.output_dir).read_classes(), CommandClass.COMMAND_ONLY
    )
    mined = MessageExclusions.from_labels(
        CommandStore(params.enrichment.commands_dir).read_classes(), CommandClass.COMMAND_ONLY
    )
    sources = EnrichmentStore(enriched).read_message_sources()
    return PairingArtifacts.load(
        PairingStore(enriched),
        PairingSources(enriched, params.rules.output_dir),
        EnrichmentExclusions(frozen, mined).for_pool(sources),
    )


def test_the_artifacts_match_their_schemas_and_are_not_empty(artifacts: PairingArtifacts) -> None:
    assert artifacts.pairs.height > 0
    assert artifacts.message_partitions.height > 0


@pytest.mark.parametrize("invariant", list(Invariant))
def test_the_split_invariant_holds(
    invariant: Invariant, artifacts: PairingArtifacts, params: enrichment_invariants.Params
) -> None:
    plan = params.enrichment.combined_plan(params.pairing)
    settings = params.pairing.model_copy(
        update={
            "messages_per_ruleset": plan.messages_per_ruleset,
            "heldout_messages_per_ruleset": plan.heldout_messages_per_ruleset,
        }
    )
    assert SplitInvariantChecker(artifacts, settings).violations(invariant) == ()


def read_tables(messages: MessageStore, pairing: PairingStore) -> dict[str, pl.DataFrame]:
    return {
        "messages": messages.read_messages().collect(),
        "message_partitions": pairing.read_message_partitions(),
        "ruleset_partitions": pairing.read_ruleset_partitions(),
        "pairs": pairing.read_pairs(),
    }


def test_the_frozen_pool_is_the_start_of_every_enriched_table(
    artifacts: PairingArtifacts, params: enrichment_invariants.Params
) -> None:
    enriched = params.enrichment.output_dir
    frozen = read_tables(
        MessageStore(params.messages.output_dir), PairingStore(params.pairing.output_dir)
    )
    prefix = EnrichmentStore(enriched).read_manifest().frozen_prefix
    assert prefix == FrozenPrefix.model_validate(
        {name: TableHash.of(table) for name, table in frozen.items()}
    )
    assert prefix.violations(read_tables(MessageStore(enriched), PairingStore(enriched))) == ()
