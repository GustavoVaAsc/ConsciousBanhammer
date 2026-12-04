"""Fixed facts of the pairing subpackage: file names, column names, roles and stream names."""

from enum import StrEnum

PAIRING_SECTION = "pairing"

PAIRS_FILE_NAME = "pairs.parquet"
RULESET_PARTITIONS_FILE_NAME = "ruleset_partitions.parquet"
MESSAGE_PARTITIONS_FILE_NAME = "message_partitions.parquet"
PAIRS_MANIFEST_FILE_NAME = "pairs_manifest.json"
INVARIANTS_REPORT_FILE_NAME = "split_invariants_report.json"
PAIR_SAMPLING_FILE_NAME = "pair_sampling.parquet"
MESSAGE_SOURCES_FILE_NAME = "message_sources.parquet"
ENRICHMENT_MANIFEST_FILE_NAME = "enrichment_manifest.json"
ENRICHMENT_INVARIANTS_REPORT_FILE_NAME = "enrichment_invariants_report.json"

SPLIT_INVARIANT_SUITE = "tests/stages/test_split_invariants.py"
ENRICHMENT_INVARIANT_SUITE = "tests/stages/test_enrichment_invariants.py"
ENRICHMENT_SECTION = "enrichment"

EXAMPLE_LIMIT = 3
MIN_FOLDS = 2
MAX_STRATUM_SPREAD = 1

FOLD_STREAM = "pairing.folds"
SAMPLING_STREAM = "pairing.sampling"
WEIGHTS_APPROXIMATE_NOTE = (
    "inclusion probabilities are approximate: duplicate groups are treated as exchangeable and the "
    "pool probability of a message is the expected share of its stratum and language, not that "
    "of its window"
)
ENRICHMENT_STREAM = "pairing.enrichment"
TRAINING_ONLY_STREAM = "pairing.training_only"

MESSAGE_FOLD = "message_fold"
RULESET_FOLD = "ruleset_fold"
PARENT_FOLD = "parent_fold"
SIZE = "len"


class Column(StrEnum):
    """Column names of the pairing artifacts and of the S1 and S2 frames it reads."""

    PAIR_ID = "pair_id"
    RULESET_ID = "ruleset_id"
    MESSAGE_ID = "message_id"
    PLATFORM = "platform"
    LANGUAGE = "language"
    RULE_COUNT = "rule_count"
    FOLD = "fold"
    ROLE = "role"
    RULESET_HELDOUT = "ruleset_heldout"
    CHANNEL_ID = "channel_id"
    DUP_GROUP_ID = "dup_group_id"
    PARENT_MESSAGE_ID = "parent_message_id"
    PARENT_TEXT = "parent_text"
    PARENT_CHANNEL_ID = "parent_channel_id"
    LEFT_OUT_REASON = "left_out_reason"
    CONTEXT_SOURCE = "context_source"
    TEXT = "text"
    SOURCE = "source"
    INCLUSION_PROBABILITY = "inclusion_probability"
    TRAINING_ONLY = "training_only"
    POOL_PROBABILITY = "pool_probability"
    DRAW_PROBABILITY = "draw_probability"
    IS_NEW = "is_new"
    STRATUM = "stratum"


class Role(StrEnum):
    """The role of a pair in the fold of its row: a test pair or a training pair (D42)."""

    TRAIN = "train"
    TEST = "test"


class LeftOutReason(StrEnum):
    """Why a message of the pool is in no fold.

    `command_only` messages are bot invocations the command filter (D39) dropped from the pool.
    `training_only` messages (D44, the AI-generated rows of an external set) are in no fold
    because they are never tested: their pairs have training rows only.
    """

    GROUP_CUT = "group_cut"
    COMMAND_ONLY = "command_only"
    TRAINING_ONLY = "training_only"


class Invariant(StrEnum):
    """The split invariants of D28 and D42 that the blocking suite checks on the artifacts."""

    PAIRS_REFERENCE_EXISTING_ROWS = "pairs_reference_existing_messages_and_rulesets"
    MESSAGE_PARTITIONS_MATCH_THE_MESSAGES = "message_partitions_match_the_messages"
    RULESET_PARTITIONS_MATCH_THE_RULESETS = "ruleset_partitions_match_the_rulesets"
    PAIRS_FOLLOW_LANGUAGE = "pairs_follow_the_language_of_message_and_ruleset"
    PAIR_ROLES_FOLLOW_THE_FOLDS = "pair_roles_follow_the_folds_of_message_and_ruleset"
    NO_TEST_MESSAGE_IN_THE_TRAIN_OF_ITS_FOLD = "no_test_message_in_the_train_of_its_fold"
    NO_HELD_OUT_RULESET_IN_THE_TRAIN_OF_ITS_FOLD = "no_held_out_ruleset_in_the_train_of_its_fold"
    NO_MESSAGE_TESTED_IN_TWO_FOLDS = "no_message_tested_in_two_folds"
    NO_DUPLICATE_GROUP_STRADDLES_FOLDS = "no_duplicate_group_straddles_folds"
    NO_CHANNEL_STRADDLES_FOLDS = "no_channel_straddles_folds"
    NO_DUPLICATE_GROUP_TWICE_IN_A_RULESET = "no_duplicate_group_twice_in_a_ruleset"
    FOLD_COUNT = "folds_are_the_configured_number_and_none_is_empty"
    EVERY_FOLD_HAS_BOTH_LANGUAGES = "every_fold_holds_both_languages"
    EVERY_RULESET_HAS_PAIRS_IN_EVERY_FOLD = "every_ruleset_has_test_pairs_in_every_fold"
    FOLDS_ARE_BALANCED = "folds_are_balanced"
    FOLD_LANGUAGE_SHARE_MATCHES = "fold_language_share_matches_the_corpus"
    EVERY_RULESET_HAS_ITS_QUOTA = "every_ruleset_has_its_quota_of_test_pairs_in_every_fold"
    PARENT_STAYS_IN_FOLD = "parent_context_stays_in_the_fold"
    NO_PAIR_IS_A_COMMAND_ONLY_MESSAGE = "no_pair_is_a_command_only_message"
    NULL_FOLD_IS_TRAINING_ONLY = "a_paired_message_in_no_fold_is_training_only"
