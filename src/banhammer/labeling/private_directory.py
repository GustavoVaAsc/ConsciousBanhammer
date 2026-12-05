"""A private directory of JSON Lines files, in the git-ignored review area (H14)."""

from collections.abc import Iterable
from pathlib import Path
from typing import Self

from pydantic import BaseModel

from banhammer.core.atomic_write import atomic_destination
from banhammer.labeling.constants import OWNER_ONLY_MODE, PRIVATE_DIRECTORY_MODE
from banhammer.labeling.errors import PilotDirectoryError


def first_symbolic_link(path: Path) -> Path | None:
    """The first of `path` and its parents that is a symbolic link, or None."""
    return next((candidate for candidate in (path, *path.parents) if candidate.is_symlink()), None)


class PrivateDirectory:
    """A directory that holds private files as JSON Lines, each written atomically.

    The directory is made 0700 and each file 0600, as the call cache is, and the staging files of
    an atomic write are inside it. A directory that is a symbolic link, or has one among its
    components, is refused before anything is created, written or read, so the private files
    cannot be redirected to another place, and a file that is a symbolic link is not read, so a
    link planted in place of a file cannot make the stage read something else. A directory that
    lies inside another private directory is given with it as its `parent`, which is made
    private first. Errors name the directory and its path, never a record.
    """

    def __init__(self, path: Path, parent: Self | None = None) -> None:
        """Remember the path, and the private directory it lies in, if any; nothing is created."""
        self._path = path
        self._parent = parent

    def write_lines(self, file_name: str, records: Iterable[BaseModel]) -> Path:
        """Write `records` to `file_name`, one JSON object per line, and return its path.

        The directory is made before the records are read, so one that fails leaves it empty.
        """
        self._prepare()
        return self.write_text(
            file_name, "".join(record.model_dump_json() + "\n" for record in records)
        )

    def write_text(self, file_name: str, text: str) -> Path:
        """Write `text` to `file_name` atomically and return its path."""
        self._prepare()
        path = self._path / file_name
        with atomic_destination(path) as temporary:
            temporary.chmod(OWNER_ONLY_MODE)
            temporary.write_text(text, encoding="utf-8")
        return path

    def read_lines[RecordT: BaseModel](
        self, file_name: str, record: type[RecordT]
    ) -> tuple[RecordT, ...] | None:
        """The records of `file_name`, or None when the file or the directory does not exist.

        Raises:
            PilotDirectoryError: The directory or the file is, or sits behind, a symbolic link.
        """
        text = self.read_text(file_name)
        if text is None:
            return None
        return tuple(record.model_validate_json(line) for line in text.splitlines())

    def read_text(self, file_name: str) -> str | None:
        """The text of `file_name`, or None when the file or the directory does not exist.

        Raises:
            PilotDirectoryError: The directory or the file is, or sits behind, a symbolic link.
        """
        self._require_no_symbolic_link()
        path = self._path / file_name
        if path.is_symlink():
            message = f"private directory {self._path}: the file {file_name} is a symlink"
            raise PilotDirectoryError(message)
        if not path.is_file():
            return None
        return path.read_text(encoding="utf-8")

    def _prepare(self) -> None:
        self._require_no_symbolic_link()
        if self._parent is not None:
            self._parent._prepare()
        self._path.mkdir(parents=True, exist_ok=True)
        self._path.chmod(PRIVATE_DIRECTORY_MODE)

    def _require_no_symbolic_link(self) -> None:
        link = first_symbolic_link(self._path)
        if link is not None:
            message = (
                f"private directory {self._path}: {link} is a symlink, and the "
                "directory must not be or sit behind one"
            )
            raise PilotDirectoryError(message)
