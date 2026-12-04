"""Fixed facts of the S5 models: the input markers, the shapes of the heads, the leet map."""

from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType
from typing import Literal

import torch

from banhammer.core.constants import SEVERITIES, Verdict

MODELS_SECTION = "models"
BENCHMARK_SECTION = "benchmark"
TRAINING_SECTION = "training"

CONTEXT_MARKER = "Context: "
MESSAGE_MARKER = "Message: "
RULE_SCOPE_MARKER = "Scope: "
RULE_EXCEPTIONS_MARKER = "Exceptions: "
RULE_FIELD_SEPARATOR = " "

VERDICT_COUNT = len(Verdict)
SEVERITY_COUNT = len(SEVERITIES)
CUTPOINT_COUNT = SEVERITY_COUNT - 1
ROW_TENSOR_DIMENSIONS = 2

PLACEHOLDER_REVISION = "0" * 40
THROUGHPUT_FILE_TEMPLATE = "throughput_{slug}.json"

TORCH_DTYPES: Mapping[str, torch.dtype] = MappingProxyType(
    {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
)

LEET_MAP: Mapping[str, str] = MappingProxyType(
    {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t"}
)
CONTEXTUAL_LEET_MAP: Mapping[str, str] = MappingProxyType({"@": "a", "$": "s"})
WORD_CHARACTER_CATEGORIES = ("L", "N")
COMBINING_MARK_CATEGORY = "Mn"
MARK_CATEGORY_PREFIX = "M"
KEPT_LETTER = "ñ"
ZERO_WIDTH_CHARACTERS = frozenset("\u200b\u200c\u200d\u2060\ufeff")
UNICODE_COMPATIBILITY_FORM: Literal["NFKC"] = "NFKC"
UNICODE_DECOMPOSED_FORM: Literal["NFD"] = "NFD"

SPECIAL_POSITIONS = 4
SYNTHETIC_STREAM = "throughput"
ATTENTION_IMPLEMENTATIONS = frozenset({"sdpa", "eager"})
START_TOKEN_ATTRIBUTES = ("cls_token_id", "bos_token_id")
END_TOKEN_ATTRIBUTES = ("sep_token_id", "eos_token_id")
SPECIAL_TOKEN_ID_ATTRIBUTES = (
    "pad_token_id",
    "bos_token_id",
    "eos_token_id",
    "cls_token_id",
    "sep_token_id",
    "mask_token_id",
    "unk_token_id",
)

INITIAL_BIAS = -1.0
INITIAL_GAP = 1.0

EXAMPLES_FILE_NAME = "training_examples.jsonl"
RULESETS_FILE_NAME = "training_rulesets.jsonl"
PREDICTIONS_FILE_NAME = "predictions.parquet"
CALIBRATION_FILE_NAME = "calibration.json"
CHECKPOINT_FILE_NAME = "checkpoint.safetensors"
FOLD_REPORT_FILE_NAME = "fold_report.json"
FOLD_DIRECTORY_TEMPLATE = "fold_{fold}"
FIRST_FOLD = 1
MIN_SPLIT_GROUPS = 2
BOUND_TOLERANCE = 1e-6
ENCODER_ID_PATTERN = r"[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9][A-Za-z0-9._-]*)?"
ENCODER_SLUG_SEPARATOR = "--"

INNER_SPLIT_STREAM = "training.inner_split"
BATCH_STREAM = "training.batches"
CONTEXT_DROPOUT_STREAM = "training.context_dropout"
SYNTHETIC_DATA_STREAM = "training.synthetic_data"

HELD_OUT_SPLIT = "held_out"
SEEN_SPLIT = "seen"
REPLY_LINK_CONTEXT = "reply_link"
NO_CONTEXT = "none"


class ExampleRole(StrEnum):
    """The role of a training example in the fold of its row: training or test row (D42)."""

    TRAIN = "train"
    TEST = "test"


class ModelKind(StrEnum):
    """Which model a fold trains: the rule-conditioned cross-encoder or the flat baseline."""

    RULE_CONDITIONED = "rule_conditioned"
    FLAT = "flat"


class PredictionColumn(StrEnum):
    """The columns of the predictions frame of one fold, as `evaluation.parse_frame` reads them.

    `models` cannot import `evaluation`, so a test checks that the two lists are the same. The
    fold is not a column: `pool_folds` adds it when the folds are pooled.
    """

    PAIR_ID = "pair_id"
    RULESET_ID = "ruleset_id"
    CHANNEL_ID = "channel_id"
    GOLD_VERDICT = "gold_verdict"
    PRED_VERDICT = "pred_verdict"
    GOLD_SEVERITY = "gold_severity"
    PRED_SEVERITY = "pred_severity"
    GOLD_RULE = "gold_rule"
    PRED_RULE = "pred_rule"
    PROBABILITY_V0 = "probability_v0"
    PROBABILITY_V1 = "probability_v1"
    PROBABILITY_V2 = "probability_v2"
    PROBABILITY_V3 = "probability_v3"
    CONTRAST_PAIR_ID = "contrast_pair_id"
    LANGUAGE = "language"
    PLATFORM = "platform"
    RULE_TYPE = "rule_type"
    SPLIT = "split"
    CLUSTER_NOVELTY = "cluster_novelty"
    CONTEXT_SOURCE = "context_source"
    IDENTITY_GROUP = "identity_group"
    DIALECT = "dialect"


PROBABILITY_COLUMNS: tuple[PredictionColumn, ...] = (
    PredictionColumn.PROBABILITY_V0,
    PredictionColumn.PROBABILITY_V1,
    PredictionColumn.PROBABILITY_V2,
    PredictionColumn.PROBABILITY_V3,
)
