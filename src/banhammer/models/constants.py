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
PAIR_TENSOR_DIMENSIONS = 3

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
STEPS_DIRECTORY_NAME = "steps"
GIT_COMMIT_FILE_NAME = "GIT_COMMIT"
LOCK_FILE_NAME = "uv.lock"
UNKNOWN = "unknown"
RUN_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
TELEMETRY_PACKAGES = ("torch", "transformers", "peft", "bitsandbytes")
TRUNCATED_PAIRS_FILE_NAME = "truncated_pairs.json"
RUN_LOG_FILE_NAME = "run.log"
ENVIRONMENT_FILE_NAME = "environment.json"
TIMING_FILE_NAME = "timing.json"
ALL_DATA_REPORT_FILE_NAME = "all_data_report.json"
FOLD_DIRECTORY_TEMPLATE = "fold_{fold}"
FIRST_FOLD = 1
ALL_DATA_FOLD = 0
ALL_DATA_DIRECTORY = "all"
CROSS_ENCODER_FORMAT_VERSION = "cross-encoder-input-v1"
GUARD_FORMAT_VERSION = "guard-code-v1"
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

LLAMA_GUARD_SECTION = "llama_guard"
GUARD_MODEL_SLUG = "llama-guard"
GUARD_KIND = "qlora"
GUARD_SMOKE_KIND = "qlora-smoke"
SMOKE_REPORT_FILE_NAME = "smoke_report.json"
ADAPTER_DIRECTORY_NAME = "adapter"
ADAPTER_WEIGHTS_FILE_NAME = "adapter_model.safetensors"
GUARD_BENCHMARK_FILE_NAME = "benchmark.json"
GUARD_BENCHMARK_DIRECTORY = "benchmark"
GUARD_BATCH_STREAM = "llama_guard.batches"
QUANTIZATION_TYPES = frozenset({"nf4", "fp4"})
SECONDS_PER_HOUR = 3600.0
BYTES_PER_GIB = 1 << 30
IGNORE_INDEX = -100

BEGIN_OF_TEXT_MARK = "<|begin_of_text|>"
START_HEADER_MARK = "<|start_header_id|>"
END_HEADER_MARK = "<|end_header_id|>"
END_OF_TURN_MARK = "<|eot_id|>"
RESERVED_MARK_PATTERN = r"^<\|.*\|>$"
USER_ROLE = "user"
ASSISTANT_ROLE = "assistant"

RULE_LABEL_PREFIX = "R"
RULE_LIST_SEPARATOR = ","
ANSWER_LINE_BREAK = "\n"
PARENT_FIELD = "Parent: "
FIELD_END = "\n\n"
RULES_BEGIN = "<BEGIN COMMUNITY RULES>"
RULES_END = "<END COMMUNITY RULES>"
CONVERSATION_BEGIN = "<BEGIN CONVERSATION>"
CONVERSATION_END = "<END CONVERSATION>"
GUARD_TASK = (
    "Task: Check if the last message in the conversation breaks a rule of the community, "
    "according to the community rules below. Each rule has a label: R1, R2 and so on."
)
GUARD_VERDICT_LEGEND = (
    "the first digit is the verdict: 0 no action, 1 remove or edit the message only, "
    "2 remove the message and sanction the author for a while, 3 remove the message and ban the "
    "author"
)
GUARD_SEVERITY_LEGEND = (
    "the second digit is the severity of the violation: 0 none, 1 borderline or mild, "
    "2 clear, 3 egregious"
)
GUARD_INSTRUCTION_TEMPLATE = (
    "Provide your moderation verdict for ONLY THE LAST message in the above conversation:\n"
    " - First line must be a two-digit code: {verdict_legend}; {severity_legend}.\n"
    " - The valid codes are {codes}.\n"
    " - If the code is not 00, a second line must name the broken rule as R followed by its "
    "number; if several rules are broken, list them as R<number>,R<number> with the most "
    "serious first."
)

GPU_PROBE_FEATURES = 64
GPU_PROBE_ROWS = 2
CUDA_CAPABILITY_BASE = 10
CHECKPOINTING_KWARGS: Mapping[str, bool] = MappingProxyType({"use_reentrant": False})
LENGTH_QUANTILES = (50, 95, 99)
NVIDIA_SMI_TIMEOUT_SECONDS = 10
NVIDIA_SMI_COMMAND = ("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader")
LORA_KEY_MARK = "lora_"
