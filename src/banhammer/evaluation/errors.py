"""Exceptions of the evaluation subpackage; their messages never carry message text (H12)."""

from banhammer.core.errors import BanhammerError


class EvaluationError(BanhammerError):
    """Base class of the exceptions of the evaluation subpackage."""


class InvalidFrameError(EvaluationError):
    """A predictions frame lacks a column, or a column holds a value the evaluation rejects."""


class MisalignedModelsError(EvaluationError):
    """The models of a paired comparison do not predict on the same pairs in the same order."""


class UnknownModelError(EvaluationError):
    """A comparison names a model that was not given, or compares a model with itself."""


class EmptyEvaluationError(EvaluationError):
    """An evaluation was asked for on no models or on no pairs."""


class AmbiguousUnitError(EvaluationError):
    """A resampling unit has rows in two clusters of one level, so it has no single owner."""


class UndefinedIntervalError(EvaluationError):
    """A power simulation needed the interval of a metric that the bootstrap left undefined."""


class FoldPoolingError(EvaluationError):
    """The test sets of the outer folds cannot be pooled into one evaluation frame (D42)."""


class PredictionFileError(EvaluationError):
    """A predictions file or the sampling table is missing or cannot be read."""
