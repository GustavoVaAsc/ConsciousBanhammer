"""Exceptions of the annotation subpackage; their messages never carry message text (H12)."""

from banhammer.core.errors import BanhammerError


class AnnotationError(BanhammerError):
    """Base class of the exceptions of the annotation subpackage."""


class ItemFileError(AnnotationError):
    """The item file is missing, has an invalid line, or repeats a pair id or a rule id."""


class LabelFileMismatchError(AnnotationError):
    """The label file holds a pair id the item file lacks: likely the wrong pair of files."""


class OutputPathError(AnnotationError):
    """The label file path is unusable: it is the item file, or it is a symbolic link."""


class SaveRefusedError(AnnotationError):
    """A save or a step was refused; the message is safe to show to the annotator."""


class InvalidLabelFormError(SaveRefusedError):
    """The annotator's form cannot be saved as a label; the message says what to fix."""


class StaleItemError(SaveRefusedError):
    """The page showed another item than the current one: the page is out of date."""


class LabelWriteError(SaveRefusedError):
    """The record could not be written to the label file, so nothing was saved."""
