"""S5 models: cross-encoder, ordinal loss, joint decode, flat baseline, keywords, benchmark.

The pieces are the rule-conditioned cross-encoder with its cumulative-link loss and joint decode,
the flat baseline, the keyword matcher and the throughput benchmark (D7, D10, D18, D25, D26).
`models` imports only `core`. `EncoderLoader` is exported lazily, so importing this package does
not import `transformers`.
"""

from importlib import import_module
from typing import TYPE_CHECKING

from banhammer.models.baseline import FlatBaseline
from banhammer.models.batching import (
    BatchTargets,
    LengthGroupedBatcher,
    ModelBatch,
    PaddingCollator,
)
from banhammer.models.classifier import RuleConditionedClassifier
from banhammer.models.constants import BENCHMARK_SECTION, MODELS_SECTION
from banhammer.models.errors import (
    InputTooLongError,
    InvalidBatchError,
    InvalidKeywordError,
    MissingPadTokenError,
    ModelsError,
    UnknownEncoderError,
    UnpinnedEncoderError,
)
from banhammer.models.input_builder import InputBuilder
from banhammer.models.joint_decoder import JointDecision, JointDecoder
from banhammer.models.keywords import KeywordHit, KeywordMatcher, NormalizedText, TextNormalizer
from banhammer.models.loaded_encoder import LoadedEncoder
from banhammer.models.multi_task_loss import MultiTaskLoss
from banhammer.models.ordinal import CumulativeLinkLoss
from banhammer.models.outputs import BaselineOutput, ClassifierOutput, LossBreakdown, Prediction
from banhammer.models.pooled_encoder import PooledEncoder
from banhammer.models.records import EncodedMessage, MessageLabels, MessageText, RuleItem
from banhammer.models.settings import (
    BenchmarkSettings,
    EncoderSpec,
    InputLayoutSettings,
    KeywordSettings,
    LengthProfile,
    LossWeights,
    ModelsSettings,
)
from banhammer.models.synthetic_messages import SyntheticMessages, TokenSpace
from banhammer.models.throughput import ThroughputBenchmark, ThroughputResult
from banhammer.models.throughput_runner import ThroughputRunner

if TYPE_CHECKING:
    from banhammer.models.encoder_loader import EncoderLoader

__all__ = [
    "BENCHMARK_SECTION",
    "MODELS_SECTION",
    "BaselineOutput",
    "BatchTargets",
    "BenchmarkSettings",
    "ClassifierOutput",
    "CumulativeLinkLoss",
    "EncodedMessage",
    "EncoderLoader",
    "EncoderSpec",
    "FlatBaseline",
    "InputBuilder",
    "InputLayoutSettings",
    "InputTooLongError",
    "InvalidBatchError",
    "InvalidKeywordError",
    "JointDecision",
    "JointDecoder",
    "KeywordHit",
    "KeywordMatcher",
    "KeywordSettings",
    "LengthGroupedBatcher",
    "LengthProfile",
    "LoadedEncoder",
    "LossBreakdown",
    "LossWeights",
    "MessageLabels",
    "MessageText",
    "MissingPadTokenError",
    "ModelBatch",
    "ModelsError",
    "ModelsSettings",
    "MultiTaskLoss",
    "NormalizedText",
    "PaddingCollator",
    "PooledEncoder",
    "Prediction",
    "RuleConditionedClassifier",
    "RuleItem",
    "SyntheticMessages",
    "TextNormalizer",
    "ThroughputBenchmark",
    "ThroughputResult",
    "ThroughputRunner",
    "TokenSpace",
    "UnknownEncoderError",
    "UnpinnedEncoderError",
]

_LAZY_LOADER = "EncoderLoader"
_LOADER_MODULE = "banhammer.models.encoder_loader"


def __getattr__(name: str) -> object:
    """Import `EncoderLoader` on first access (PEP 562)."""
    if name == _LAZY_LOADER:
        return getattr(import_module(_LOADER_MODULE), name)
    message = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(message)
