"""Fixed facts of the training-data build: file name, column names, reasons and label origins."""

from enum import StrEnum

import polars as pl

TRAINING_DATA_REPORT_FILE_NAME = "training_data_report.json"

SYNTHETIC_SOURCE = "synthetic"
SYNTHETIC_MESSAGE_PREFIX = "synthetic-"
EXAMPLE_ID_PATTERN = r"^[a-z0-9][a-z0-9_.-]{0,63}$"
FOLD_ROLE_SEPARATOR = "/"
TRAINING_DATA_SECTION = "training_data"

SAMPLING_NAME = "sampling"
MESSAGES_NAME = "messages"
CHANNELS_NAME = "channels"


class Column(StrEnum):
    """Column names of the frames the build reads (the artifacts of S3, S2 and S4) and joins."""

    PAIR_ID = "pair_id"
    RULESET_ID = "ruleset_id"
    MESSAGE_ID = "message_id"
    LANGUAGE = "language"
    FOLD = "fold"
    ROLE = "role"
    RULESET_HELDOUT = "ruleset_heldout"
    PARENT_TEXT = "parent_text"
    PARENT_MESSAGE_ID = "parent_message_id"
    INVOCATION = "invocation"
    SOURCE = "source"
    INCLUSION_PROBABILITY = "inclusion_probability"
    CHANNEL_ID = "channel_id"
    TEXT = "text"
    VERDICT = "verdict"
    SEVERITY = "severity"
    RULE_IDS = "rule_ids"
    LABEL_ORIGIN = "label_origin"
    LEAD_VERDICT = "lead_verdict"
    REASON = "reason"


class LeftOutReason(StrEnum):
    """Why a pair, or its training rows, are not in the training data.

    `no_label` is a pair with no row in the Step-B labels (a partial run) and no human label;
    `lead_failed` a pair the lead model refused or failed and no human label covers; neither is
    ever a V0. `dev_message` is the training rows of a message in the owner's dev draw and
    `dev_parent` the training rows whose parent is such a message. `minor_excluded` is every row
    of a pair the minors guard flags (D44).
    """

    NO_LABEL = "no_label"
    LEAD_FAILED = "lead_failed"
    DEV_MESSAGE = "dev_message"
    DEV_PARENT = "dev_parent"
    MINOR_EXCLUDED = "minor_excluded"


class LabelOrigin(StrEnum):
    """Where the label of a row comes from: the lead model, the owner, or a synthetic example."""

    LEAD = "lead"
    HUMAN = "human"
    SYNTHETIC = "synthetic"


LABEL_COLUMN_TYPES: dict[str, pl.DataType | type[pl.DataType]] = {
    Column.PAIR_ID.value: pl.String,
    Column.VERDICT.value: pl.String,
    Column.SEVERITY.value: pl.Int64,
    Column.RULE_IDS.value: pl.List(pl.String),
}
