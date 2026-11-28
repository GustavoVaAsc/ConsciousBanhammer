"""The server index of the source dataset (`servers.json`): each server and its locale.

Functional module: one stateless reader.
"""

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from banhammer.messages.constants import MAX_LOCALE_CHARS, SERVER_ID_PATTERN
from banhammer.messages.errors import SourceFormatError


class ServerRecord(BaseModel):
    """The two fields of a server entry that selection needs; the rest of the entry is dropped.

    The id becomes part of a file name and of a download pattern, so it must be digits only.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    id: str = Field(pattern=f"^{SERVER_ID_PATTERN}$")
    preferred_locale: str = Field(max_length=MAX_LOCALE_CHARS)


_INDEX = TypeAdapter(list[ServerRecord])


def read_server_index(path: Path) -> list[ServerRecord]:
    """Read the server entries of the index file at `path`.

    Raises:
        SourceFormatError: The file cannot be read, is not a JSON array of server objects, or an
            entry lacks a valid `id` or `preferred_locale`. The message names the number of
            failing entries, never a value.
    """
    try:
        return _INDEX.validate_json(path.read_bytes())
    except OSError as error:
        message = f"cannot read the server index {path.name}: {type(error).__name__}"
        raise SourceFormatError(message) from error
    except ValidationError as error:
        message = f"server index {path.name} is invalid: {error.error_count()} error(s)"
        raise SourceFormatError(message) from None
