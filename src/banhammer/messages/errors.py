"""Exceptions of the messages subpackage."""

from banhammer.core.errors import BanhammerError


class MessagesError(BanhammerError):
    """Base class of the exceptions of the messages subpackage."""


class SourceFormatError(MessagesError):
    """A source file is missing, has an unsupported format, or holds values it cannot read."""


class SourceDownloadError(MessagesError):
    """The source dataset could not be downloaded at its pinned revision."""


class ServerSelectionError(MessagesError):
    """The server index or the file sizes cannot yield the configured selection."""


class MessageSchemaError(MessagesError):
    """A frame does not satisfy its boundary schema; the message names checks, never data."""


class LanguageDetectionError(MessagesError):
    """The language detector cannot be built from the configured languages."""


class SamplingError(MessagesError):
    """The sampler received a frame or parameters it cannot work with."""


class DeduplicationError(MessagesError):
    """The duplicate search received input it cannot work with."""


class MiningError(MessagesError):
    """A mining signal or the mining design received input or settings it cannot work with."""


class MinorContentError(MiningError):
    """The messages selected to be written still hold content the minors guard flags."""


class ScreeningError(MessagesError):
    """A screening worker failed or died; the message names the exception type and counts only."""


class ExternalSetError(MessagesError):
    """An external set cannot be downloaded, verified or read into the messages schema."""


class IdsOnlyFileError(ExternalSetError):
    """An external set's file holds ids and no text; the set is dropped, never hydrated."""
