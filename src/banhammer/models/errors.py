"""Exceptions of the models subpackage; their messages never carry message text (H12)."""

from banhammer.core.errors import BanhammerError


class ModelsError(BanhammerError):
    """Base class of the exceptions of the models subpackage."""


class InputTooLongError(ModelsError):
    """The rule item leaves no room for the message in the input window, and is never cut."""


class InvalidBatchError(ModelsError):
    """A batch is empty, ragged, or its labels do not match its items."""


class InvalidKeywordError(ModelsError):
    """A keyword is empty after normalization, so it would match everywhere."""


class UnpinnedEncoderError(ModelsError):
    """An encoder of the benchmark still has the placeholder revision in `params.yaml`."""


class UnknownEncoderError(ModelsError):
    """The benchmark was asked for an encoder that `params.yaml` does not list."""


class MissingPadTokenError(ModelsError):
    """A tokenizer has no padding token, so a batch cannot be padded."""


class TrainingDataError(ModelsError):
    """Training examples are inconsistent, leak across a fold, or a file of them is malformed."""


class InnerSplitError(ModelsError):
    """The training rows of a fold cannot be split into training and validation rows."""


class CalibrationError(ModelsError):
    """Temperature scaling cannot be fitted, or was asked to run under inference mode."""


class CheckpointError(ModelsError):
    """A checkpoint is not a safetensors file, or does not fit the model it is loaded into."""


class MetricsClosedError(ModelsError):
    """Metrics were logged outside the `with` block of `DvcLiveMetrics`."""


class NonFiniteLossError(ModelsError):
    """The training loss became NaN or infinite, so the run cannot continue."""


class NotFastTokenizerError(ModelsError):
    """A snapshot's tokenizer is not a fast one, which the input builder needs."""


class InvalidEncoderIdError(ModelsError):
    """A model id cannot name a directory: it holds characters outside a Hub repository id."""


class EncoderSlugCollisionError(ModelsError):
    """Two listed encoders would write to the same output directory."""


class GuardInputTooLongError(ModelsError):
    """A ruleset's rules leave no room for one message token in the guard's window, never cut."""


class GuardVocabularyError(ModelsError):
    """The guard's tokenizer lacks a template token, or writes an answer in several tokens."""


class GuardTemplateInjectionError(ModelsError):
    """Text that is not part of the template encodes to a reserved chat-template token."""


class WallClockLimitError(ModelsError):
    """A run reached `llama_guard.max_hours`; it saved what it had and stopped."""


class GuardEnvironmentError(ModelsError):
    """The GPU, its driver or bitsandbytes cannot run the 4-bit guard."""
