"""Exceptions of the training_data subpackage; their messages never carry message text (H12)."""

from banhammer.core.errors import BanhammerError


class TrainingDataBuildError(BanhammerError):
    """The inputs of the training data are incomplete or inconsistent, or a row is not valid."""
