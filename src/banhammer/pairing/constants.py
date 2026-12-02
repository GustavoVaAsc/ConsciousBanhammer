"""Fixed facts of the pairing subpackage: file names, column names, partitions and patterns."""

from enum import StrEnum

PAIRING_SECTION = "pairing"

PAIRS_FILE_NAME = "pairs.parquet"
RULESET_PARTITIONS_FILE_NAME = "ruleset_partitions.parquet"
MESSAGE_PARTITIONS_FILE_NAME = "message_partitions.parquet"
PAIRS_MANIFEST_FILE_NAME = "pairs_manifest.json"
INVARIANTS_REPORT_FILE_NAME = "split_invariants_report.json"

SPLIT_INVARIANT_SUITE = "tests/stages/test_split_invariants.py"

TEST_PARTITION = "test"
FOLD_PREFIX = "fold_"
PARTITION_PATTERN = r"^(test|fold_[1-9][0-9]*)$"
PAIR_ID_SEPARATOR = "|"
EXAMPLE_LIMIT = 3
MIN_FOLDS = 2
MAX_STRATUM_SPREAD = 1

HOLDOUT_STREAM = "pairing.holdout"
SAMPLING_STREAM = "pairing.sampling"


class Column(StrEnum):
    """Column names of the pairing artifacts and of the S1 and S2 frames it reads."""

    PAIR_ID = "pair_id"
    RULESET_ID = "ruleset_id"
    MESSAGE_ID = "message_id"
    PLATFORM = "platform"
    LANGUAGE = "language"
    RULE_COUNT = "rule_count"
    PARTITION = "partition"
    CHANNEL_ID = "channel_id"
    DUP_GROUP_ID = "dup_group_id"
    PARENT_MESSAGE_ID = "parent_message_id"
    PARENT_TEXT = "parent_text"
    PARENT_CHANNEL_ID = "parent_channel_id"
    LEFT_OUT_REASON = "left_out_reason"
    CONTEXT_SOURCE = "context_source"
    TEXT = "text"
    CLUSTER_ID = "cluster_id"
    RULE_ID = "rule_id"


class LeftOutReason(StrEnum):
    """Why a message of the pool is in no partition.

    `command_only` messages are bot invocations the command filter (D39) dropped from the pool.
    """

    NO_RULESET = "no_ruleset"
    GROUP_CUT = "group_cut"
    COMMAND_ONLY = "command_only"


class Invariant(StrEnum):
    """The split invariants of D28 that the blocking suite checks on the artifacts."""

    PAIRS_REFERENCE_EXISTING_ROWS = "pairs_reference_existing_messages_and_rulesets"
    MESSAGE_PARTITIONS_MATCH_THE_MESSAGES = "message_partitions_match_the_messages"
    RULESET_PARTITIONS_MATCH_THE_RULESETS = "ruleset_partitions_match_the_rulesets"
    PAIRS_FOLLOW_LANGUAGE = "pairs_follow_the_language_of_message_and_ruleset"
    PAIRS_FOLLOW_PARTITION = "pair_partition_is_the_partition_of_message_and_ruleset"
    NO_MESSAGE_IN_TWO_PARTITIONS = "no_message_in_two_partitions"
    NO_DUPLICATE_GROUP_STRADDLES = "no_duplicate_group_straddles_partitions"
    NO_CHANNEL_STRADDLES = "no_channel_straddles_partitions"
    NO_DUPLICATE_GROUP_TWICE_IN_A_RULESET = "no_duplicate_group_twice_in_a_ruleset"
    TEST_HOLDS_THE_HELD_OUT_RULESETS = "test_partition_holds_exactly_the_held_out_rulesets"
    HELD_OUT_COUNTS = "held_out_counts_match_the_settings"
    HELD_OUT_HAS_A_NEW_CLUSTER = "every_held_out_ruleset_has_a_cluster_absent_from_training"
    FOLD_COUNT = "folds_are_the_configured_number_and_none_is_empty"
    EVERY_RULESET_HAS_PAIRS = "every_ruleset_has_pairs"
    FOLDS_ARE_BALANCED = "folds_are_balanced"
    HELD_OUT_LANGUAGE_SHARE = "held_out_language_share_matches_training"
    BELOW_QUOTA_IS_REPORTED = "a_ruleset_below_quota_is_reported_in_the_manifest"
    PARENT_STAYS_IN_PARTITION = "parent_context_stays_in_the_partition"
    NO_PAIR_IS_A_COMMAND_ONLY_MESSAGE = "no_pair_is_a_command_only_message"
