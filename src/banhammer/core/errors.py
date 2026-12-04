"""Exceptions shared by every subpackage."""


class BanhammerError(Exception):
    """Base class of every exception this project raises on purpose."""


class SettingsError(BanhammerError):
    """The params file is missing, unreadable, or does not match its settings model."""


class SettingsDefinitionError(BanhammerError):
    """A settings model gives a field a default, so a key missing from `params.yaml` would pass."""


class UnknownKeyError(BanhammerError):
    """A key was looked up in a union-find that has never seen it."""


class InvalidKeyError(BanhammerError):
    """A union-find key is not a plain `str` or `int`, or not of the kind the instance holds."""


class ModelSnapshotError(BanhammerError):
    """A model snapshot could not be downloaded at its pinned revision."""


class UnrecordedWeightsHashError(ModelSnapshotError):
    """The sha256 of a pickle-only model's weights file is not recorded yet, so it is not read."""


class WeightsHashMismatchError(ModelSnapshotError):
    """A downloaded weights file does not have the sha256 recorded for its model and revision."""


class ConvertedSnapshotError(ModelSnapshotError):
    """A converted snapshot differs from the manifest written when it was converted."""


class InvalidPickleWeightsError(ModelSnapshotError):
    """A pickle weights file is not a flat dict of tensors that `weights_only` loading accepts."""


class HumanLabelFileError(BanhammerError):
    """A file of human verdict labels has a line that is not a valid `HumanVerdictLabel`."""
