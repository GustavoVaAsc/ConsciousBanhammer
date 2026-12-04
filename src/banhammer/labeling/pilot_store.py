"""Reads and writes the files of the pilot export, in the review area and beside the labels."""

from collections.abc import Iterable
from pathlib import Path

from pydantic import BaseModel

from banhammer.core.atomic_write import atomic_destination
from banhammer.labeling.constants import (
    OWNER_ONLY_MODE,
    PILOT_DEV_IDS_FILE_NAME,
    PILOT_EXPORT_FILE_NAME,
    PILOT_REPORT_FILE_NAME,
    PILOT_STRATA_FILE_NAME,
    PRIVATE_DIRECTORY_MODE,
)
from banhammer.labeling.errors import PilotDirectoryError
from banhammer.labeling.pilot_records import PilotDevId, PilotItem, PilotReport, PilotStratum


class PilotStore:
    """The files of the pilot export; each is written atomically, as JSON lines (never CSV).

    The export, the hidden key and the dev ids go to the review directory, which is
    `review/messages/pilot` (see `PilotSettings`) and which git ignores whole: the export holds
    message text, and the key and the dev ids would show the annotator what the judge said
    (H14). The directory is made 0700 and each file 0600, as the call cache is, and the staging
    files of an atomic write are inside it. A review directory that is a symbolic link, or has
    one among its components, is refused before anything is created or written, so the private
    files cannot be redirected to another place. The report holds counts only and goes beside the
    Stage-1 labels.
    """

    def __init__(self, review_dir: Path, report_dir: Path) -> None:
        """Remember the review directory and the report directory; both are created on write."""
        self._review_dir = review_dir
        self._report_dir = report_dir

    def write_export(self, items: Iterable[PilotItem]) -> Path:
        """Write the items the annotator will see, one JSON object per line."""
        return self._write_private_lines(PILOT_EXPORT_FILE_NAME, items)

    def write_strata(self, strata: Iterable[PilotStratum]) -> Path:
        """Write the hidden key, one pair id and Stage-1 verdict per line."""
        return self._write_private_lines(PILOT_STRATA_FILE_NAME, strata)

    def write_dev_ids(self, dev_ids: Iterable[PilotDevId]) -> Path:
        """Write the pair ids of the held-back dev set, one per line."""
        return self._write_private_lines(PILOT_DEV_IDS_FILE_NAME, dev_ids)

    def write_report(self, report: PilotReport) -> Path:
        """Write the counts of the draw as JSON."""
        path = self._report_dir / PILOT_REPORT_FILE_NAME
        path.parent.mkdir(parents=True, exist_ok=True)
        with atomic_destination(path) as temporary:
            temporary.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return path

    def _require_no_symbolic_link(self) -> None:
        for candidate in (self._review_dir, *self._review_dir.parents):
            if candidate.is_symlink():
                message = f"{candidate}: the pilot directory must not be or sit behind a symlink"
                raise PilotDirectoryError(message)

    def _write_private_lines(self, file_name: str, records: Iterable[BaseModel]) -> Path:
        self._require_no_symbolic_link()
        self._review_dir.mkdir(parents=True, exist_ok=True)
        self._review_dir.chmod(PRIVATE_DIRECTORY_MODE)
        path = self._review_dir / file_name
        with atomic_destination(path) as temporary:
            temporary.chmod(OWNER_ONLY_MODE)
            temporary.write_text(
                "".join(record.model_dump_json() + "\n" for record in records), encoding="utf-8"
            )
        return path
