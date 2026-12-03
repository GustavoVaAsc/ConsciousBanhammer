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
