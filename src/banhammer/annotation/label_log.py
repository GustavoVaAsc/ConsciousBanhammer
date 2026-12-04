"""The append-only file of human labels."""

import os
from pathlib import Path

from banhammer.annotation.constants import LABEL_FILE_MODE
from banhammer.annotation.errors import LabelWriteError, OutputPathError
from banhammer.core.records import HumanVerdictLabel

NEWLINE = b"\n"


class LabelLog:
    """Appends records to the label file, one JSON line each, flushed to disk before returning.

    The file is opened in append mode for every record (never through a symbolic link), written
    with a single `write`, and fsynced, so a crash leaves whole lines only except for a torn
    last line, which the reader refuses by number. If the file does not end in a newline the
    record starts with one, so it is never glued to a torn line. A correction is a new line;
    nothing is ever rewritten. The file holds ids and labels, never message text (H14), so it is
    created with the ordinary umask mode.
    """

    def __init__(self, path: Path, item_path: Path) -> None:
        """Take the label file and the item file, which it must not be.

        Raises:
            OutputPathError: The label file is the item file (also through a link) or is itself
                a symbolic link.
        """
        if path.is_symlink():
            message = f"{path}: the label file must not be a symbolic link"
            raise OutputPathError(message)
        if path.exists() and item_path.exists() and path.samefile(item_path):
            message = f"{path}: the label file is the item file"
            raise OutputPathError(message)
        self._path = path

    @property
    def path(self) -> Path:
        """The label file."""
        return self._path

    def append(self, label: HumanVerdictLabel) -> None:
        """Write one record and fsync it.

        Raises:
            LabelWriteError: The file cannot be written; nothing was saved.
        """
        line = label.model_dump_json().encode("utf-8") + NEWLINE
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._write(NEWLINE + line if self._lacks_final_newline() else line)
        except OSError as error:
            message = f"the label file cannot be written ({type(error).__name__}); nothing saved"
            raise LabelWriteError(message) from None

    def _lacks_final_newline(self) -> bool:
        if not self._path.exists() or self._path.stat().st_size == 0:
            return False
        with self._path.open("rb") as existing:
            existing.seek(-1, os.SEEK_END)
            return existing.read(1) != NEWLINE

    def _write(self, data: bytes) -> None:
        flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW
        with os.fdopen(os.open(self._path, flags, LABEL_FILE_MODE), "ab") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
