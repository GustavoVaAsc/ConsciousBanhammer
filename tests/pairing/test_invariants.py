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
    FOLDS,
    INVARIANT_SETTINGS,
    PAIRS_PER_FOLD,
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


def with_rows(artifacts: PairingArtifacts, *rows: dict[str, object]) -> PairingArtifacts:
    extra = pl.DataFrame(rows, schema=artifacts.pairs.schema)
    return replace(artifacts, pairs=pl.concat([artifacts.pairs, extra]))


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


def left_out(artifacts: PairingArtifacts, message_id: str, reason: str) -> PairingArtifacts:
    copies = artifacts.message_partitions.with_columns(
        fold=pl.when(pl.col("message_id") == message_id).then(None).otherwise(pl.col("fold")),
        left_out_reason=pl.when(pl.col("message_id") == message_id)
        .then(pl.lit(reason))
        .otherwise(pl.col("left_out_reason")),
    )
    return replace(artifacts, message_partitions=copies)


@pytest.mark.parametrize("name", list(Invariant))
def test_consistent_artifacts_break_no_invariant(name: str) -> None:
    assert violations(valid_artifacts(), name) == ()


@pytest.mark.parametrize("name", list(Invariant))
def test_consistent_artifacts_break_no_invariant_under_the_repository_tolerances(
    name: str,
) -> None:
    settings = REPOSITORY_INVARIANT_SETTINGS.model_copy(
        update={
            "outer_folds": FOLDS,
            "messages_per_ruleset": PAIRS_PER_RULESET,
            "heldout_messages_per_ruleset": PAIRS_PER_FOLD,
        }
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
    copies = artifacts.message_partitions.filter(pl.col("message_id") != "en-1-m0")
    found = violations(
        replace(artifacts, message_partitions=copies),
        Invariant.MESSAGE_PARTITIONS_MATCH_THE_MESSAGES,
    )
    assert any("en-1-m0" in line for line in found)


@pytest.mark.parametrize("column", ["channel_id", "dup_group_id", "language"])
def test_a_copy_that_differs_from_the_source_message_is_a_violation(column: str) -> None:
    artifacts = valid_artifacts()
    copies = reassign(
        artifacts.message_partitions, "message_id", ["en-1-m0"], **{column: "changed"}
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
        artifacts.message_partitions, "message_id", ["en-1-m0", "en-2-m0"], dup_group_id="same"
    )
    mutated = replace(artifacts, message_partitions=copies)
    assert violations(mutated, Invariant.MESSAGE_PARTITIONS_MATCH_THE_MESSAGES)
    assert violations(mutated, Invariant.NO_DUPLICATE_GROUP_STRADDLES_FOLDS) == ()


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


def test_a_test_row_outside_the_fold_of_its_message_is_a_violation() -> None:
    artifacts = valid_artifacts()
    moved = artifacts.pairs.with_columns(
        fold=pl.when((pl.col("pair_id") == "en-b|en-1-m0") & (pl.col("role") == "test"))
        .then(pl.lit(3))
        .otherwise(pl.col("fold"))
    )
    found = violations(replace(artifacts, pairs=moved), Invariant.PAIR_ROLES_FOLLOW_THE_FOLDS)
    assert any("outside the fold of their message" in line for line in found)


def test_a_wrong_held_out_flag_is_a_violation() -> None:
    artifacts = valid_artifacts()
    flipped = artifacts.pairs.with_columns(
        ruleset_heldout=pl.when((pl.col("pair_id") == "en-b|en-1-m0") & (pl.col("role") == "test"))
        .then(pl.lit(value=True))
        .otherwise(pl.col("ruleset_heldout"))
    )
    found = violations(replace(artifacts, pairs=flipped), Invariant.PAIR_ROLES_FOLLOW_THE_FOLDS)
    assert any("held-out flag" in line for line in found)


def test_a_pair_missing_from_a_training_set_is_a_violation() -> None:
    artifacts = valid_artifacts()
    kept = artifacts.pairs.filter(
        ~((pl.col("pair_id") == "en-b|en-1-m0") & (pl.col("role") == "train"))
    )
    found = violations(replace(artifacts, pairs=kept), Invariant.PAIR_ROLES_FOLLOW_THE_FOLDS)
    assert any("en-b|en-1-m0" in line for line in found)


def test_a_pair_without_its_test_row_is_a_violation() -> None:
    artifacts = valid_artifacts()
    kept = artifacts.pairs.filter(
        ~((pl.col("pair_id") == "en-b|en-1-m0") & (pl.col("role") == "test"))
    )
    assert violations(replace(artifacts, pairs=kept), Invariant.PAIR_ROLES_FOLLOW_THE_FOLDS)


def stolen_row(role: str, fold: int, ruleset: str, message: str) -> dict[str, object]:
    return {
        "pair_id": f"{ruleset}|{message}",
        "ruleset_id": ruleset,
        "message_id": message,
        "language": "en",
        "fold": fold,
        "role": role,
        "ruleset_heldout": False,
        "parent_message_id": None,
        "parent_channel_id": None,
        "parent_text": None,
        "context_source": "none",
    }


def test_a_test_message_in_the_training_set_of_its_fold_is_a_violation() -> None:
    mutated = with_rows(valid_artifacts(), stolen_row("train", 1, "en-b", "en-1-m0"))
    found = violations(mutated, Invariant.NO_TEST_MESSAGE_IN_THE_TRAIN_OF_ITS_FOLD)
    assert found
    assert "fold 1" in found[0]
    assert "en-1-m0" in found[0]


def test_a_message_in_the_training_set_of_another_fold_is_not_a_violation() -> None:
    artifacts = valid_artifacts()
    assert any(
        row["role"] == "train" and row["message_id"] == "en-1-m0" and row["fold"] != 1
        for row in artifacts.pairs.iter_rows(named=True)
    )
    assert violations(artifacts, Invariant.NO_TEST_MESSAGE_IN_THE_TRAIN_OF_ITS_FOLD) == ()


def test_a_held_out_ruleset_in_the_training_set_of_its_fold_is_a_violation() -> None:
    mutated = with_rows(valid_artifacts(), stolen_row("train", 1, "en-a", "en-2-m0"))
    found = violations(mutated, Invariant.NO_HELD_OUT_RULESET_IN_THE_TRAIN_OF_ITS_FOLD)
    assert found
    assert "fold 1" in found[0]
    assert "en-a" in found[0]


def test_a_ruleset_trained_in_a_fold_that_does_not_hold_it_out_is_not_a_violation() -> None:
    artifacts = valid_artifacts()
    assert violations(artifacts, Invariant.NO_HELD_OUT_RULESET_IN_THE_TRAIN_OF_ITS_FOLD) == ()
    trained = artifacts.pairs.filter((pl.col("role") == "train") & (pl.col("ruleset_id") == "en-a"))
    assert trained.height > 0
    assert 1 not in trained["fold"].to_list()


def test_a_message_tested_in_two_folds_is_a_violation() -> None:
    mutated = with_rows(valid_artifacts(), stolen_row("test", 2, "en-a", "en-1-m0"))
    found = violations(mutated, Invariant.NO_MESSAGE_TESTED_IN_TWO_FOLDS)
    assert found
    assert "en-1-m0" in found[0]


def test_a_duplicate_group_in_two_folds_is_a_violation() -> None:
    artifacts = valid_artifacts()
    messages = reassign(
        artifacts.messages, "message_id", ["en-1-m0", "en-2-m0"], dup_group_id="shared-group"
    )
    found = violations(
        replace(artifacts, messages=messages), Invariant.NO_DUPLICATE_GROUP_STRADDLES_FOLDS
    )
    assert found
    assert "shared-group" in found[0]


def test_a_duplicate_group_with_a_left_out_member_is_not_a_violation() -> None:
    artifacts = left_out(valid_artifacts(), "en-2-m0", "group_cut")
    messages = reassign(
        artifacts.messages, "message_id", ["en-1-m0", "en-2-m0"], dup_group_id="shared-group"
    )
    mutated = replace(artifacts, messages=messages)
    assert violations(mutated, Invariant.NO_DUPLICATE_GROUP_STRADDLES_FOLDS) == ()


def test_a_channel_in_two_folds_is_a_violation() -> None:
    artifacts = valid_artifacts()
    messages = reassign(
        artifacts.messages, "message_id", ["en-1-m0", "en-2-m0"], channel_id="shared-channel"
    )
    found = violations(replace(artifacts, messages=messages), Invariant.NO_CHANNEL_STRADDLES_FOLDS)
    assert found
    assert "shared-channel" in found[0]


def test_a_duplicate_group_paired_twice_with_a_ruleset_is_a_violation() -> None:
    artifacts = valid_artifacts()
    messages = reassign(
        artifacts.messages, "message_id", ["en-1-m0", "en-1-m1"], dup_group_id="twins"
    )
    found = violations(
        replace(artifacts, messages=messages), Invariant.NO_DUPLICATE_GROUP_TWICE_IN_A_RULESET
    )
    assert found
    assert "en-a/twins" in found[0]


def test_a_fold_number_without_rulesets_is_a_violation() -> None:
    artifacts = valid_artifacts()
    partitions = reassign(artifacts.ruleset_partitions, "ruleset_id", ["en-c", "es-c"], fold=4)
    assert violations(replace(artifacts, ruleset_partitions=partitions), Invariant.FOLD_COUNT)


def test_a_different_number_of_folds_than_configured_is_a_violation() -> None:
    settings = INVARIANT_SETTINGS.model_copy(update={"outer_folds": 4, "messages_per_ruleset": 8})
    assert violations(valid_artifacts(), Invariant.FOLD_COUNT, settings)


def test_a_fold_without_a_held_out_ruleset_of_a_language_is_a_violation() -> None:
    artifacts = valid_artifacts()
    partitions = reassign(artifacts.ruleset_partitions, "ruleset_id", ["es-c"], fold=1)
    found = violations(
        replace(artifacts, ruleset_partitions=partitions), Invariant.EVERY_FOLD_HAS_BOTH_LANGUAGES
    )
    assert any("fold 3" in line and "es" in line for line in found)


def test_a_fold_whose_test_set_lacks_a_language_is_a_violation() -> None:
    artifacts = valid_artifacts()
    kept = artifacts.pairs.filter(
        ~((pl.col("fold") == 2) & (pl.col("role") == "test") & (pl.col("language") == "es"))
    )
    found = violations(replace(artifacts, pairs=kept), Invariant.EVERY_FOLD_HAS_BOTH_LANGUAGES)
    assert any("fold 2" in line and "es" in line for line in found)


def test_a_ruleset_without_test_pairs_in_a_fold_is_a_violation() -> None:
    artifacts = valid_artifacts()
    kept = artifacts.pairs.filter(
        ~((pl.col("ruleset_id") == "en-a") & (pl.col("fold") == 2) & (pl.col("role") == "test"))
    )
    found = violations(
        replace(artifacts, pairs=kept), Invariant.EVERY_RULESET_HAS_PAIRS_IN_EVERY_FOLD
    )
    assert found
    assert "fold 2" in found[0]
    assert "en-a" in found[0]


def test_an_empty_fold_counts_as_a_fold_of_size_zero() -> None:
    settings = INVARIANT_SETTINGS.model_copy(update={"outer_folds": 4, "messages_per_ruleset": 8})
    found = violations(valid_artifacts(), Invariant.FOLDS_ARE_BALANCED, settings)
    assert any("4" in line for line in found)


def test_a_fold_far_larger_than_the_others_is_a_violation() -> None:
    artifacts = valid_artifacts()
    extra = artifacts.pairs.filter((pl.col("fold") == 1) & (pl.col("role") == "test")).with_columns(
        pair_id=pl.col("pair_id") + "-x", message_id=pl.col("message_id") + "-x"
    )
    mutated = replace(artifacts, pairs=pl.concat([artifacts.pairs, extra, extra]))
    assert violations(mutated, Invariant.FOLDS_ARE_BALANCED)


def test_the_repository_tolerance_rejects_a_fold_with_twice_the_test_pairs() -> None:
    artifacts = valid_artifacts()
    extra = artifacts.pairs.filter((pl.col("fold") == 1) & (pl.col("role") == "test")).with_columns(
        pair_id=pl.col("pair_id") + "-x", message_id=pl.col("message_id") + "-x"
    )
    mutated = replace(artifacts, pairs=pl.concat([artifacts.pairs, extra]))
    settings = REPOSITORY_INVARIANT_SETTINGS.model_copy(
        update={
            "outer_folds": FOLDS,
            "messages_per_ruleset": PAIRS_PER_RULESET,
            "heldout_messages_per_ruleset": PAIRS_PER_FOLD,
        }
    )
    assert violations(mutated, Invariant.FOLDS_ARE_BALANCED, settings)


def test_the_training_rows_do_not_count_towards_the_size_of_a_fold() -> None:
    artifacts = valid_artifacts()
    extra = artifacts.pairs.filter(
        (pl.col("fold") == 1) & (pl.col("role") == "train")
    ).with_columns(pair_id=pl.col("pair_id") + "-x", message_id=pl.col("message_id") + "-x")
    mutated = replace(artifacts, pairs=pl.concat([artifacts.pairs, extra, extra, extra]))
    assert violations(mutated, Invariant.FOLDS_ARE_BALANCED) == ()


def test_a_stratum_piled_into_one_fold_is_a_violation() -> None:
    artifacts = valid_artifacts()
    stratum = pl.DataFrame(
        {
            "ruleset_id": ["en-d", "en-e", "en-f"],
            "language": "en",
            "platform": "discord",
            "rule_count": 5,
            "fold": 1,
        },
        schema_overrides={"rule_count": pl.Int64, "fold": pl.Int64},
    )
    partitions = pl.concat([artifacts.ruleset_partitions, stratum])
    assert violations(
        replace(artifacts, ruleset_partitions=partitions), Invariant.FOLDS_ARE_BALANCED
    )


def test_a_fold_whose_spanish_share_is_far_from_the_corpus_share_is_a_violation() -> None:
    artifacts = valid_artifacts()
    partitions = reassign(artifacts.ruleset_partitions, "ruleset_id", ["es-b"], fold=1)
    found = violations(
        replace(artifacts, ruleset_partitions=partitions), Invariant.FOLD_LANGUAGE_SHARE_MATCHES
    )
    assert found
    assert "fold 2" in found[0]
    assert "above 0.2" in found[0]


def test_a_gap_within_the_tolerance_is_not_a_violation() -> None:
    artifacts = valid_artifacts()
    partitions = reassign(artifacts.ruleset_partitions, "ruleset_id", ["es-b"], fold=1)
    settings = INVARIANT_SETTINGS.model_copy(update={"fold_language_share_tolerance": 0.6})
    assert (
        violations(
            replace(artifacts, ruleset_partitions=partitions),
            Invariant.FOLD_LANGUAGE_SHARE_MATCHES,
            settings,
        )
        == ()
    )


def test_a_ruleset_below_its_quota_in_a_fold_is_a_violation() -> None:
    artifacts = valid_artifacts()
    kept = artifacts.pairs.filter(~(pl.col("pair_id") == "en-a|en-1-m0"))
    found = violations(replace(artifacts, pairs=kept), Invariant.EVERY_RULESET_HAS_ITS_QUOTA)
    assert found
    assert "en-a" in found[0]


def test_a_ruleset_above_its_quota_in_a_fold_is_a_violation() -> None:
    artifacts = valid_artifacts()
    extra = artifacts.pairs.filter(
        (pl.col("pair_id") == "en-a|en-1-m0") & (pl.col("role") == "test")
    ).with_columns(pair_id=pl.col("pair_id") + "-x", message_id=pl.col("message_id") + "-x")
    mutated = replace(artifacts, pairs=pl.concat([artifacts.pairs, extra]))
    assert violations(mutated, Invariant.EVERY_RULESET_HAS_ITS_QUOTA)


def test_a_skewed_quota_is_met_by_more_pairs_in_the_heldout_fold_only() -> None:
    artifacts = valid_artifacts()
    settings = INVARIANT_SETTINGS.model_copy(
        update={"messages_per_ruleset": 5, "heldout_messages_per_ruleset": 3}
    )
    assert violations(artifacts, Invariant.EVERY_RULESET_HAS_ITS_QUOTA, settings)


def test_a_fold_with_far_fewer_messages_of_a_language_is_unbalanced() -> None:
    artifacts = valid_artifacts()
    thin = artifacts.message_partitions.with_columns(
        fold=pl.when((pl.col("language") == "es") & (pl.col("fold") != 1))
        .then(pl.lit(1, dtype=pl.Int64))
        .otherwise(pl.col("fold"))
    )
    found = violations(
        replace(artifacts, message_partitions=thin),
        Invariant.FOLDS_ARE_BALANCED,
        REPOSITORY_INVARIANT_SETTINGS.model_copy(
            update={
                "outer_folds": FOLDS,
                "messages_per_ruleset": PAIRS_PER_RULESET,
                "heldout_messages_per_ruleset": PAIRS_PER_FOLD,
            }
        ),
    )
    assert any("es messages" in line for line in found)


def test_a_parent_in_the_same_channel_and_fold_is_not_a_violation() -> None:
    mutated = with_parent(valid_artifacts(), "en-1-m1", "en-1-m0", "ch-en-1")
    assert violations(mutated, Invariant.PARENT_STAYS_IN_FOLD) == ()


def test_a_parent_outside_the_pool_in_the_same_channel_is_not_a_violation() -> None:
    mutated = with_parent(valid_artifacts(), "en-1-m1", "raw-parent", "ch-en-1")
    assert violations(mutated, Invariant.PARENT_STAYS_IN_FOLD) == ()


def test_a_parent_in_another_channel_is_a_violation() -> None:
    mutated = with_parent(valid_artifacts(), "en-1-m1", "raw-parent", "ch-en-elsewhere")
    assert violations(mutated, Invariant.PARENT_STAYS_IN_FOLD)


def test_a_parent_whose_channel_is_in_another_fold_is_a_violation() -> None:
    mutated = with_parent(valid_artifacts(), "en-1-m1", "raw-parent", "ch-en-2")
    found = violations(mutated, Invariant.PARENT_STAYS_IN_FOLD)
    assert any("fold" in line for line in found)


def test_a_parent_message_in_another_fold_is_a_violation() -> None:
    mutated = with_parent(valid_artifacts(), "en-1-m1", "en-2-m0", "ch-en-1")
    assert violations(mutated, Invariant.PARENT_STAYS_IN_FOLD)


def test_a_parent_message_cut_out_of_its_group_is_a_violation() -> None:
    artifacts = left_out(
        with_parent(valid_artifacts(), "en-1-m1", "en-1-m0", "ch-en-1"), "en-1-m0", "group_cut"
    )
    found = violations(artifacts, Invariant.PARENT_STAYS_IN_FOLD)
    assert any("cut" in line for line in found)


def test_a_parent_is_judged_by_the_fold_of_the_message_not_that_of_each_training_row() -> None:
    mutated = with_parent(valid_artifacts(), "en-1-m1", "en-1-m0", "ch-en-1")
    trained = mutated.pairs.filter(
        (pl.col("message_id") == "en-1-m1") & (pl.col("role") == "train")
    )
    assert trained["fold"].n_unique() > 1
    assert violations(mutated, Invariant.PARENT_STAYS_IN_FOLD) == ()


def with_command_only(artifacts: PairingArtifacts, message_id: str) -> PairingArtifacts:
    exclusions = MessageExclusions(
        artifacts.exclusions.judged_ids, artifacts.exclusions.excluded_ids | {message_id}
    )
    return replace(artifacts, exclusions=exclusions)


def left_out_as_command_only(artifacts: PairingArtifacts, message_id: str) -> PairingArtifacts:
    left = left_out(artifacts, message_id, "command_only")
    pairs = artifacts.pairs.filter(pl.col("message_id") != message_id)
    return replace(left, pairs=pairs)


def test_a_command_only_message_that_is_left_out_and_unpaired_is_not_a_violation() -> None:
    artifacts = left_out_as_command_only(valid_artifacts(), "en-1-m0")
    mutated = with_command_only(artifacts, "en-1-m0")
    assert violations(mutated, Invariant.NO_PAIR_IS_A_COMMAND_ONLY_MESSAGE) == ()


def test_a_pair_of_a_command_only_message_is_a_violation() -> None:
    mutated = with_command_only(valid_artifacts(), "en-1-m0")
    found = violations(mutated, Invariant.NO_PAIR_IS_A_COMMAND_ONLY_MESSAGE)
    assert any("pair(s) whose message was classed command_only" in line for line in found)
    assert any("en-a|en-1-m0" in line for line in found)


def test_a_message_without_a_flag_is_a_violation() -> None:
    artifacts = valid_artifacts()
    flags = MessageExclusions(artifacts.exclusions.judged_ids - {"en-1-m0"}, frozenset())
    found = violations(
        replace(artifacts, exclusions=flags), Invariant.NO_PAIR_IS_A_COMMAND_ONLY_MESSAGE
    )
    assert any("without a command flag" in line and "en-1-m0" in line for line in found)


def test_a_flag_for_a_message_outside_the_pool_is_a_violation() -> None:
    artifacts = valid_artifacts()
    flags = MessageExclusions(artifacts.exclusions.judged_ids | {"ghost"}, frozenset())
    found = violations(
        replace(artifacts, exclusions=flags), Invariant.NO_PAIR_IS_A_COMMAND_ONLY_MESSAGE
    )
    assert any("absent from the messages boundary" in line and "ghost" in line for line in found)


def test_a_command_only_message_the_folds_keep_is_a_violation() -> None:
    artifacts = with_command_only(valid_artifacts(), "en-1-m0")
    pairs = artifacts.pairs.filter(pl.col("message_id") != "en-1-m0")
    found = violations(replace(artifacts, pairs=pairs), Invariant.NO_PAIR_IS_A_COMMAND_ONLY_MESSAGE)
    assert any("do not leave out as command_only" in line for line in found)


def test_a_message_left_out_as_command_only_without_a_flag_is_a_violation() -> None:
    artifacts = left_out_as_command_only(valid_artifacts(), "en-1-m0")
    found = violations(artifacts, Invariant.NO_PAIR_IS_A_COMMAND_ONLY_MESSAGE)
    assert any("that the command flags do not exclude" in line for line in found)
