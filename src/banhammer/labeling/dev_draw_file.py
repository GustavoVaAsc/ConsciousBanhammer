"""The tracked copy of the owner's dev draw: pair ids only, sorted, never a text or a half."""

from collections.abc import Iterable
from pathlib import Path

from pydantic import ValidationError

from banhammer.core.atomic_write import atomic_destination
from banhammer.labeling.constants import DEV_DRAW_FILE_NAME
from banhammer.labeling.dev_records import DevDrawId
from banhammer.labeling.errors import DevDrawError
from banhammer.labeling.private_directory import first_symbolic_link


class DevDrawFile:
    """The git-tracked file `dev_draw.jsonl`: the pair ids of the owner's dev draw, sorted.

    The owner labels the items of the draw, so the draw must not change under them. The private
    files of the draw (`review/messages/pilot/dev/`) are git-ignored, so the ids are also kept
    here, in the directory `dev_export.draw_dir` (`review/messages`, which git tracks and which
    holds ids and labels only, H14). The file holds nothing but ids, sorted by `pair_id`, so
    neither its content nor its order reveals the half of the draw a pair came from: that
    hidden key lives only in the private `dev_ids.jsonl`, a DVC out. Every id is checked
    against the pattern of a pair id before it is written, so no text can reach the file.

    The file is a guard: while it exists the stage never draws again from scratch, and it stops
    when the private draw does not cover its ids. It is rewritten from the private draw. A
    symbolic link as the file or among the components of its directory is refused.
    """

    def __init__(self, directory: Path) -> None:
        """Remember the directory; nothing is read or created."""
        self._directory = directory
        self._path = directory / DEV_DRAW_FILE_NAME

    def read(self) -> tuple[str, ...] | None:
        """The pair ids in the file, or None when the file does not exist.

        Raises:
            DevDrawError: The file is, or sits behind, a symbolic link; a line is not a record
                with a pair id and nothing else; or an id appears twice.
        """
        self._require_no_symbolic_link()
        if not self._path.is_file():
            return None
        lines = self._path.read_text(encoding="utf-8").splitlines()
        ids = tuple(self._read_line(number, line) for number, line in enumerate(lines, start=1))
        if len(set(ids)) != len(ids):
            message = (
                f"{self._path}: a pair id appears more than once in the tracked dev draw; "
                f"restore the file with `git checkout -- {self._path}`"
            )
            raise DevDrawError(message)
        return ids

    def write(self, pair_ids: Iterable[str]) -> Path:
        """Write the ids sorted, one record per line, atomically, and return the path.

        Raises:
            DevDrawError: An id does not have the form of a pair id, or the directory or the
                file is, or sits behind, a symbolic link.
        """
        self._require_no_symbolic_link()
        records = [self._record(pair_id) for pair_id in sorted(pair_ids)]
        self._directory.mkdir(parents=True, exist_ok=True)
        with atomic_destination(self._path) as temporary:
            temporary.write_text(
                "".join(record.model_dump_json() + "\n" for record in records), encoding="utf-8"
            )
        return self._path

    def _read_line(self, number: int, line: str) -> str:
        try:
            return DevDrawId.model_validate_json(line).pair_id
        except ValidationError:
            message = (
                f"{self._path}: line {number} is not a record with a pair id and nothing else; "
                f"restore the file with `git checkout -- {self._path}`"
            )
            raise DevDrawError(message) from None

    def _record(self, pair_id: str) -> DevDrawId:
        try:
            return DevDrawId(pair_id=pair_id)
        except ValidationError:
            message = (
                "a pair id of the dev draw does not have the form "
                "<ruleset id>|discord:<16 hex>:<message id>, so it is not written to "
                f"{self._path}; check that `pairs.parquet` is the output of `pairs_build`"
            )
            raise DevDrawError(message) from None

    def _require_no_symbolic_link(self) -> None:
        link = first_symbolic_link(self._path)
        if link is not None:
            message = (
                f"{self._path}: {link} is a symlink, and the tracked dev draw must not be "
                "or sit behind one; replace it with the real directory or file"
            )
            raise DevDrawError(message)
