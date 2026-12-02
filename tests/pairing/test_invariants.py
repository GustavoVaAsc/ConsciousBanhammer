from dataclasses import replace

import polars as pl
import pytest

from banhammer.pairing import (
    Invariant,
    MessageExclusions,
    PairingArtifacts,
    SplitInvariantChecker,
)
from pairing_frames import (
    INVARIANT_SETTINGS,
    PAIRS_PER_RULESET,
    REPOSITORY_INVARIANT_SETTINGS,
    valid_artifacts,
)


def violations(
    artifacts: PairingArtifacts, name: str, settings: object = INVARIANT_SETTINGS
) -> tuple[str, ...]:
    return SplitInvariantChecker(artifacts, settings).violations(name)  # type: ignore[arg-type]


def reassign(frame: pl.DataFrame, key: str, ids: list[str], **values: object) -> pl.DataFrame:
    """`frame` with the given column values set on the rows whose `key` is in `ids`."""
    return frame.with_columns(
        pl.when(pl.col(key).is_in(ids)).then(pl.lit(value)).otherwise(pl.col(column)).alias(column)
        for column, value in values.items()
    )


def move_pairs(artifacts: PairingArtifacts, message_id: str, partition: str) -> PairingArtifacts:
    pairs = reassign(artifacts.pairs, "message_id", [message_id], partition=partition)
    return replace(artifacts, pairs=pairs)


def move_messages(artifacts: PairingArtifacts, message_id: str, partition: str) -> PairingArtifacts:
    copies = reassign(artifacts.message_partitions, "message_id", [message_id], partition=partition)
    return replace(artifacts, message_partitions=copies)


def with_parent(
    artifacts: PairingArtifacts, message_id: str, parent_id: str, channel: str
) -> PairingArtifacts:
    pairs = reassign(
        artifacts.pairs,
        "message_id",
        [message_id],
        parent_message_id=parent_id,
        parent_channel_id=channel,
        parent_text="a parent",
        context_source="reply_link",
    )
    return replace(artifacts, pairs=pairs)


@pytest.mark.parametrize("name", list(Invariant))
def test_consistent_artifacts_break_no_invariant(name: str) -> None:
    assert violations(valid_artifacts(), name) == ()


@pytest.mark.parametrize("name", list(Invariant))
def test_consistent_artifacts_break_no_invariant_under_the_repository_tolerances(
    name: str,
) -> None:
    settings = REPOSITORY_INVARIANT_SETTINGS.model_copy(
        update={"n_folds": 2, "messages_per_ruleset": PAIRS_PER_RULESET}
    )
    assert violations(valid_artifacts(), name, settings) == ()


def test_an_unknown_invariant_is_an_error() -> None:
    with pytest.raises(KeyError):
        violations(valid_artifacts(), "no_such_invariant")


def test_a_pair_with_an_unknown_message_is_a_violation() -> None:
    artifacts = valid_artifacts()
    unknown = artifacts.pairs.with_columns(message_id=pl.lit("ghost")).head(1)
    mutated = replace(artifacts, pairs=pl.concat([artifacts.pairs, unknown]))
    found = violations(mutated, Invariant.PAIRS_REFERENCE_EXISTING_ROWS)
    assert found
    assert "message" in found[0]


def test_a_pair_with_an_unknown_ruleset_is_a_violation() -> None:
    artifacts = valid_artifacts()
    mutated = replace(
        artifacts, pairs=artifacts.pairs.with_columns(ruleset_id=pl.lit("ghost-ruleset"))
    )
    found = violations(mutated, Invariant.PAIRS_REFERENCE_EXISTING_ROWS)
    assert any("ruleset" in line for line in found)


def test_a_message_partitions_row_for_an_unknown_message_is_a_violation() -> None:
    artifacts = valid_artifacts()
    extra = artifacts.message_partitions.head(1).with_columns(message_id=pl.lit("ghost"))
    copies = pl.concat([artifacts.message_partitions, extra])
    found = violations(
        replace(artifacts, message_partitions=copies),
        Invariant.MESSAGE_PARTITIONS_MATCH_THE_MESSAGES,
    )
    assert any("ghost" in line for line in found)


def test_a_message_missing_from_the_message_partitions_is_a_violation() -> None:
    artifacts = valid_artifacts()
    copies = artifacts.message_partitions.filter(pl.col("message_id") != "en-a-m0")
    found = violations(
        replace(artifacts, message_partitions=copies),
        Invariant.MESSAGE_PARTITIONS_MATCH_THE_MESSAGES,
    )
    assert any("en-a-m0" in line for line in found)


@pytest.mark.parametrize("column", ["channel_id", "dup_group_id", "language"])
def test_a_copy_that_differs_from_the_source_message_is_a_violation(column: str) -> None:
    artifacts = valid_artifacts()
    copies = reassign(
        artifacts.message_partitions, "message_id", ["en-a-m0"], **{column: "changed"}
    )
    found = violations(
        replace(artifacts, message_partitions=copies),
        Invariant.MESSAGE_PARTITIONS_MATCH_THE_MESSAGES,
    )
    assert found
    assert column in found[0]


def test_a_changed_group_only_in_the_message_partitions_is_caught_by_the_copy_check() -> None:
    artifacts = valid_artifacts()
    copies = reassign(
        artifacts.message_partitions, "message_id", ["en-test-m0", "en-a-m0"], dup_group_id="same"
    )
    mutated = replace(artifacts, message_partitions=copies)
    assert violations(mutated, Invariant.MESSAGE_PARTITIONS_MATCH_THE_MESSAGES)
    assert violations(mutated, Invariant.NO_DUPLICATE_GROUP_STRADDLES) == ()


@pytest.mark.parametrize("column", ["language", "platform", "rule_count"])
def test_a_ruleset_copy_that_differs_from_the_source_is_a_violation(column: str) -> None:
    artifacts = valid_artifacts()
    value: object = 99 if column == "rule_count" else "changed"
    copies = reassign(artifacts.ruleset_partitions, "ruleset_id", ["en-a"], **{column: value})
    found = violations(
        replace(artifacts, ruleset_partitions=copies),
        Invariant.RULESET_PARTITIONS_MATCH_THE_RULESETS,
    )
    assert found
    assert column in found[0]


def test_a_pair_across_languages_is_a_violation() -> None:
    artifacts = valid_artifacts()
    pairs = reassign(artifacts.pairs, "ruleset_id", ["en-a"], language="es")
    assert violations(replace(artifacts, pairs=pairs), Invariant.PAIRS_FOLLOW_LANGUAGE)


def test_a_pair_outside_the_partition_of_its_ruleset_is_a_violation() -> None:
    mutated = move_pairs(valid_artifacts(), "en-a-m0", "test")
    assert violations(mutated, Invariant.PAIRS_FOLLOW_PARTITION)


def test_a_pair_whose_message_sits_in_another_partition_is_a_violation() -> None:
    mutated = move_messages(valid_artifacts(), "en-a-m0", "fold_2")
    assert violations(mutated, Invariant.PAIRS_FOLLOW_PARTITION)


def test_a_message_in_a_test_pair_and_a_training_pair_is_a_violation() -> None:
    artifacts = valid_artifacts()
    stolen = artifacts.pairs.filter(pl.col("message_id") == "en-test-m0").with_columns(
        ruleset_id=pl.lit("en-a"), pair_id=pl.lit("en-a|en-test-m0"), partition=pl.lit("fold_1")
    )
    mutated = replace(artifacts, pairs=pl.concat([artifacts.pairs, stolen]))
    found = violations(mutated, Invariant.NO_MESSAGE_IN_TWO_PARTITIONS)
    assert found
    assert "en-test-m0" in found[0]


def test_a_duplicate_group_in_two_partitions_is_a_violation() -> None:
    artifacts = valid_artifacts()
    messages = reassign(
        artifacts.messages, "message_id", ["en-test-m0", "en-a-m0"], dup_group_id="shared-group"
    )
    found = violations(
        replace(artifacts, messages=messages), Invariant.NO_DUPLICATE_GROUP_STRADDLES
    )
    assert found
    assert "shared-group" in found[0]


def test_a_duplicate_group_with_a_left_out_member_is_not_a_violation() -> None:
    artifacts = valid_artifacts()
    messages = reassign(
        artifacts.messages, "message_id", ["en-test-m0", "en-a-m0"], dup_group_id="shared-group"
    )
    copies = artifacts.message_partitions.with_columns(
        partition=pl.when(pl.col("message_id") == "en-a-m0")
        .then(None)
        .otherwise(pl.col("partition")),
        left_out_reason=pl.when(pl.col("message_id") == "en-a-m0")
        .then(pl.lit("group_cut"))
        .otherwise(pl.col("left_out_reason")),
    )
    mutated = replace(artifacts, messages=messages, message_partitions=copies)
    assert violations(mutated, Invariant.NO_DUPLICATE_GROUP_STRADDLES) == ()


def test_a_channel_in_two_partitions_is_a_violation() -> None:
    artifacts = valid_artifacts()
    messages = reassign(
        artifacts.messages, "message_id", ["en-test-m0", "en-a-m0"], channel_id="shared-channel"
    )
    found = violations(replace(artifacts, messages=messages), Invariant.NO_CHANNEL_STRADDLES)
    assert found
    assert "shared-channel" in found[0]


def test_a_duplicate_group_paired_twice_with_a_ruleset_is_a_violation() -> None:
    artifacts = valid_artifacts()
    messages = reassign(
        artifacts.messages, "message_id", ["en-a-m0", "en-a-m1"], dup_group_id="twins"
    )
    found = violations(
        replace(artifacts, messages=messages), Invariant.NO_DUPLICATE_GROUP_TWICE_IN_A_RULESET
    )
    assert found
    assert "en-a/twins" in found[0]


def test_a_held_out_ruleset_paired_in_a_training_partition_is_a_violation() -> None:
    artifacts = valid_artifacts()
    pairs = reassign(artifacts.pairs, "ruleset_id", ["en-test"], partition="fold_1")
    assert violations(replace(artifacts, pairs=pairs), Invariant.TEST_HOLDS_THE_HELD_OUT_RULESETS)


def test_a_training_ruleset_paired_in_the_test_partition_is_a_violation() -> None:
    artifacts = valid_artifacts()
    pairs = reassign(artifacts.pairs, "ruleset_id", ["en-a"], partition="test")
    assert violations(replace(artifacts, pairs=pairs), Invariant.TEST_HOLDS_THE_HELD_OUT_RULESETS)


def test_more_held_out_rulesets_than_configured_is_a_violation() -> None:
    settings = INVARIANT_SETTINGS.model_copy(
        update={"holdout": INVARIANT_SETTINGS.holdout.model_copy(update={"en": 2})}
    )
    found = violations(valid_artifacts(), Invariant.HELD_OUT_COUNTS, settings)
    assert found
    assert "en" in found[0]


def test_a_held_out_ruleset_whose_clusters_all_occur_in_training_is_a_violation() -> None:
    artifacts = valid_artifacts()
    clusters = artifacts.clusters.filter(pl.col("cluster_id") != "c-new-en")
    found = violations(replace(artifacts, clusters=clusters), Invariant.HELD_OUT_HAS_A_NEW_CLUSTER)
    assert found
    assert "en-test" in found[0]


def test_a_ruleset_without_pairs_is_a_violation() -> None:
    artifacts = valid_artifacts()
    pairs = artifacts.pairs.filter(pl.col("ruleset_id") != "es-b")
    found = violations(replace(artifacts, pairs=pairs), Invariant.EVERY_RULESET_HAS_PAIRS)
    assert found
    assert "es-b" in found[0]


def test_a_fold_number_without_rulesets_is_a_violation() -> None:
    artifacts = valid_artifacts()
    partitions = artifacts.ruleset_partitions.with_columns(
        partition=pl.col("partition").str.replace("fold_2", "fold_3")
    )
    assert violations(replace(artifacts, ruleset_partitions=partitions), Invariant.FOLD_COUNT)


def test_a_different_number_of_folds_than_configured_is_a_violation() -> None:
    settings = INVARIANT_SETTINGS.model_copy(update={"n_folds": 3})
    assert violations(valid_artifacts(), Invariant.FOLD_COUNT, settings)


def test_an_empty_fold_counts_as_a_fold_of_size_zero() -> None:
    artifacts = valid_artifacts()
    settings = INVARIANT_SETTINGS.model_copy(update={"n_folds": 3})
    found = violations(artifacts, Invariant.FOLDS_ARE_BALANCED, settings)
    assert any("fold_3" in line for line in found)


def test_a_fold_far_larger_than_the_others_is_a_violation() -> None:
    artifacts = valid_artifacts()
    extra = artifacts.pairs.filter(pl.col("partition") == "fold_1").with_columns(
        pair_id=pl.col("pair_id") + "-extra", message_id=pl.col("message_id") + "-extra"
    )
    mutated = replace(artifacts, pairs=pl.concat([artifacts.pairs, extra, extra]))
    assert violations(mutated, Invariant.FOLDS_ARE_BALANCED)


def test_the_repository_tolerance_rejects_a_fold_with_twice_the_pairs() -> None:
    artifacts = valid_artifacts()
    extra = artifacts.pairs.filter(pl.col("partition") == "fold_1").with_columns(
        pair_id=pl.col("pair_id") + "-extra", message_id=pl.col("message_id") + "-extra"
    )
    mutated = replace(artifacts, pairs=pl.concat([artifacts.pairs, extra]))
    settings = REPOSITORY_INVARIANT_SETTINGS.model_copy(update={"n_folds": 2})
    assert violations(mutated, Invariant.FOLDS_ARE_BALANCED, settings)


def test_a_stratum_piled_into_one_fold_is_a_violation() -> None:
    artifacts = valid_artifacts()
    stratum = pl.DataFrame(
        {
            "ruleset_id": ["en-c", "en-d", "en-e"],
            "language": "en",
            "platform": "discord",
            "rule_count": 5,
            "partition": "fold_1",
        },
        schema_overrides={"rule_count": pl.Int64},
    )
    partitions = pl.concat([artifacts.ruleset_partitions, stratum])
    assert violations(
        replace(artifacts, ruleset_partitions=partitions), Invariant.FOLDS_ARE_BALANCED
    )


def first_corpus_artifacts() -> PairingArtifacts:
    artifacts = valid_artifacts()
    partitions = artifacts.ruleset_partitions.filter(pl.col("ruleset_id") != "en-b")
    return replace(artifacts, ruleset_partitions=partitions)


def test_the_repository_tolerance_accepts_the_language_share_gap_of_the_first_corpus() -> None:
    found = violations(
        first_corpus_artifacts(), Invariant.HELD_OUT_LANGUAGE_SHARE, REPOSITORY_INVARIANT_SETTINGS
    )
    assert found == ()


def test_the_repository_tolerance_rejects_a_language_share_gap_above_it() -> None:
    artifacts = valid_artifacts()
    partitions = artifacts.ruleset_partitions.filter(
        ~pl.col("ruleset_id").is_in(["en-b", "es-b"])
    ).with_columns(
        language=pl.when(pl.col("ruleset_id") == "es-a")
        .then(pl.lit("en"))
        .otherwise(pl.col("language"))
    )
    found = violations(
        replace(artifacts, ruleset_partitions=partitions),
        Invariant.HELD_OUT_LANGUAGE_SHARE,
        REPOSITORY_INVARIANT_SETTINGS,
    )
    assert found
    assert "above 0.2" in found[0]


def test_a_tolerance_of_a_tenth_rejects_the_language_share_gap_of_the_first_corpus() -> None:
    settings = REPOSITORY_INVARIANT_SETTINGS.model_copy(update={"holdout_share_tolerance": 0.1})
    found = violations(first_corpus_artifacts(), Invariant.HELD_OUT_LANGUAGE_SHARE, settings)
    assert found
    assert "0.167" in found[0]


def test_a_held_out_language_share_far_from_the_training_share_is_a_violation() -> None:
    artifacts = valid_artifacts()
    partitions = reassign(
        artifacts.ruleset_partitions, "ruleset_id", ["en-test"], partition="fold_1"
    )
    assert violations(
        replace(artifacts, ruleset_partitions=partitions), Invariant.HELD_OUT_LANGUAGE_SHARE
    )


def test_a_ruleset_below_quota_that_the_manifest_does_not_report_is_a_violation() -> None:
    artifacts = valid_artifacts()
    pairs = artifacts.pairs.filter(pl.col("message_id") != "en-a-m0")
    found = violations(replace(artifacts, pairs=pairs), Invariant.BELOW_QUOTA_IS_REPORTED)
    assert found
    assert "en-a" in found[0]


def test_a_ruleset_below_quota_that_the_manifest_reports_is_not_a_violation() -> None:
    artifacts = valid_artifacts()
    pairs = artifacts.pairs.filter(pl.col("message_id") != "en-a-m0")
    messages = reassign(
        artifacts.messages, "message_id", ["en-a-m0", "en-a-m1"], dup_group_id="one-group"
    )
    counts = artifacts.manifest.counts.model_copy(update={"pair_shortfall": {"en-a": 1}})
    manifest = artifacts.manifest.model_copy(update={"counts": counts})
    mutated = replace(artifacts, pairs=pairs, messages=messages, manifest=manifest)
    assert violations(mutated, Invariant.BELOW_QUOTA_IS_REPORTED) == ()


def test_a_reported_shortfall_while_duplicate_groups_remained_is_a_violation() -> None:
    artifacts = valid_artifacts()
    pairs = artifacts.pairs.filter(pl.col("message_id") != "en-a-m0")
    counts = artifacts.manifest.counts.model_copy(update={"pair_shortfall": {"en-a": 1}})
    manifest = artifacts.manifest.model_copy(update={"counts": counts})
    found = violations(
        replace(artifacts, pairs=pairs, manifest=manifest), Invariant.BELOW_QUOTA_IS_REPORTED
    )
    assert any("duplicate groups" in line for line in found)


def test_a_ruleset_above_quota_is_a_violation() -> None:
    artifacts = valid_artifacts()
    extra = artifacts.pairs.head(1).with_columns(
        pair_id=pl.col("pair_id") + "-extra", message_id=pl.col("message_id") + "-extra"
    )
    mutated = replace(artifacts, pairs=pl.concat([artifacts.pairs, extra]))
    assert violations(mutated, Invariant.BELOW_QUOTA_IS_REPORTED)


def test_a_parent_in_the_same_channel_and_partition_is_not_a_violation() -> None:
    mutated = with_parent(valid_artifacts(), "en-a-m1", "en-a-m0", "ch-en-a")
    assert violations(mutated, Invariant.PARENT_STAYS_IN_PARTITION) == ()


def test_a_parent_outside_the_pool_in_the_same_channel_is_not_a_violation() -> None:
    mutated = with_parent(valid_artifacts(), "en-a-m1", "raw-parent", "ch-en-a")
    assert violations(mutated, Invariant.PARENT_STAYS_IN_PARTITION) == ()


def test_a_parent_in_another_channel_is_a_violation() -> None:
    mutated = with_parent(valid_artifacts(), "en-a-m1", "raw-parent", "ch-en-b")
    assert violations(mutated, Invariant.PARENT_STAYS_IN_PARTITION)


def test_a_parent_whose_channel_is_in_the_test_partition_is_a_violation() -> None:
    mutated = with_parent(valid_artifacts(), "en-a-m1", "raw-parent", "ch-en-test")
    found = violations(mutated, Invariant.PARENT_STAYS_IN_PARTITION)
    assert any("partition" in line for line in found)


def test_a_parent_message_in_another_partition_is_a_violation() -> None:
    mutated = with_parent(valid_artifacts(), "en-a-m1", "en-test-m0", "ch-en-a")
    assert violations(mutated, Invariant.PARENT_STAYS_IN_PARTITION)


def test_a_parent_message_cut_out_of_its_group_is_a_violation() -> None:
    artifacts = with_parent(valid_artifacts(), "en-a-m1", "en-a-m0", "ch-en-a")
    copies = artifacts.message_partitions.with_columns(
        partition=pl.when(pl.col("message_id") == "en-a-m0")
        .then(None)
        .otherwise(pl.col("partition")),
        left_out_reason=pl.when(pl.col("message_id") == "en-a-m0")
        .then(pl.lit("group_cut"))
        .otherwise(pl.col("left_out_reason")),
    )
    found = violations(
        replace(artifacts, message_partitions=copies), Invariant.PARENT_STAYS_IN_PARTITION
    )
    assert any("cut" in line for line in found)


def with_command_only(artifacts: PairingArtifacts, message_id: str) -> PairingArtifacts:
    exclusions = MessageExclusions(
        artifacts.exclusions.judged_ids, artifacts.exclusions.excluded_ids | {message_id}
    )
    return replace(artifacts, exclusions=exclusions)


def left_out_as_command_only(artifacts: PairingArtifacts, message_id: str) -> PairingArtifacts:
    copies = artifacts.message_partitions.with_columns(
        partition=pl.when(pl.col("message_id") == message_id)
        .then(None)
        .otherwise(pl.col("partition")),
        left_out_reason=pl.when(pl.col("message_id") == message_id)
        .then(pl.lit("command_only"))
        .otherwise(pl.col("left_out_reason")),
    )
    pairs = artifacts.pairs.filter(pl.col("message_id") != message_id)
    return replace(artifacts, message_partitions=copies, pairs=pairs)


def test_a_command_only_message_that_is_left_out_and_unpaired_is_not_a_violation() -> None:
    artifacts = left_out_as_command_only(valid_artifacts(), "en-a-m0")
    mutated = with_command_only(artifacts, "en-a-m0")
    assert violations(mutated, Invariant.NO_PAIR_IS_A_COMMAND_ONLY_MESSAGE) == ()


def test_a_pair_of_a_command_only_message_is_a_violation() -> None:
    mutated = with_command_only(valid_artifacts(), "en-a-m0")
    found = violations(mutated, Invariant.NO_PAIR_IS_A_COMMAND_ONLY_MESSAGE)
    assert any("pair(s) whose message was classed command_only" in line for line in found)
    assert any("en-a|en-a-m0" in line for line in found)


def test_a_message_without_a_flag_is_a_violation() -> None:
    artifacts = valid_artifacts()
    flags = MessageExclusions(artifacts.exclusions.judged_ids - {"en-a-m0"}, frozenset())
    found = violations(
        replace(artifacts, exclusions=flags), Invariant.NO_PAIR_IS_A_COMMAND_ONLY_MESSAGE
    )
    assert any("without a command flag" in line and "en-a-m0" in line for line in found)


def test_a_flag_for_a_message_outside_the_pool_is_a_violation() -> None:
    artifacts = valid_artifacts()
    flags = MessageExclusions(artifacts.exclusions.judged_ids | {"ghost"}, frozenset())
    found = violations(
        replace(artifacts, exclusions=flags), Invariant.NO_PAIR_IS_A_COMMAND_ONLY_MESSAGE
    )
    assert any("absent from the messages boundary" in line and "ghost" in line for line in found)


def test_a_command_only_message_the_partitions_keep_is_a_violation() -> None:
    artifacts = with_command_only(valid_artifacts(), "en-a-m0")
    pairs = artifacts.pairs.filter(pl.col("message_id") != "en-a-m0")
    found = violations(replace(artifacts, pairs=pairs), Invariant.NO_PAIR_IS_A_COMMAND_ONLY_MESSAGE)
    assert any("do not leave out as command_only" in line for line in found)


def test_a_message_left_out_as_command_only_without_a_flag_is_a_violation() -> None:
    artifacts = left_out_as_command_only(valid_artifacts(), "en-a-m0")
    found = violations(artifacts, Invariant.NO_PAIR_IS_A_COMMAND_ONLY_MESSAGE)
    assert any("that the command flags do not exclude" in line for line in found)
