"""Fixed facts of the S5 models: the input markers, the shapes of the heads, the leet map."""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Literal

import torch

from banhammer.core.constants import SEVERITIES, Verdict

MODELS_SECTION = "models"
BENCHMARK_SECTION = "benchmark"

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
