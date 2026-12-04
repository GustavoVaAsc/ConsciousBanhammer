"""Reads and writes the files of the pilot export and of the dev draw, in the review area."""

from collections.abc import Iterable
from pathlib import Path

from pydantic import BaseModel

from banhammer.core.atomic_write import atomic_destination
from banhammer.labeling.constants import (
    DEV_DIRECTORY_NAME,
    DEV_IDS_FILE_NAME,
    DEV_ITEMS_FILE_NAME,
    DEV_REPORT_FILE_NAME,
    PILOT_DEV_IDS_FILE_NAME,
    PILOT_EXPORT_FILE_NAME,
    PILOT_REPORT_FILE_NAME,
    PILOT_STRATA_FILE_NAME,
)
from banhammer.labeling.dev_records import DevReport, DevStratum
from banhammer.labeling.pilot_records import PilotDevId, PilotItem, PilotReport, PilotStratum
from banhammer.labeling.private_directory import PrivateDirectory


class PilotStore:
    """The files of the pilot export and of the owner's dev draw; each is written atomically.

    The export, the hidden key and the dev ids go to the review directory, which is
    `review/messages/pilot` (see `PilotDirectorySettings`) and which git ignores whole: the
    export holds message text, and the key and the dev ids would show the annotator what the
    judge said (H14). The files of the pilot are in that directory and those of the dev draw in
    its subdirectory `dev`, so a draw never touches the other's files. The dev ids and the half
    of each pair are one file. Both directories are
    private to the owner (`PrivateDirectory`): 0700 for the directories, 0600 for the files, and
    a link anywhere on the path is refused. The reports hold counts only and go beside the
    Stage-1 labels.
    """

    def __init__(self, review_dir: Path, report_dir: Path) -> None:
        """Remember the review directory and the report directory; both are created on write."""
        self._review = PrivateDirectory(review_dir)
        self._dev = PrivateDirectory(review_dir / DEV_DIRECTORY_NAME, parent=self._review)
        self._report_dir = report_dir

    def write_export(self, items: Iterable[PilotItem]) -> Path:
        """Write the items the annotator will see, one JSON object per line."""
        return self._review.write_lines(PILOT_EXPORT_FILE_NAME, items)

    def write_strata(self, strata: Iterable[PilotStratum]) -> Path:
        """Write the hidden key, one pair id and Stage-1 verdict per line."""
        return self._review.write_lines(PILOT_STRATA_FILE_NAME, strata)

    def write_dev_ids(self, dev_ids: Iterable[PilotDevId]) -> Path:
        """Write the pair ids of the held-back dev set, one per line."""
        return self._review.write_lines(PILOT_DEV_IDS_FILE_NAME, dev_ids)

    def write_report(self, report: PilotReport) -> Path:
        """Write the counts of the draw as JSON."""
        return self._write_report(PILOT_REPORT_FILE_NAME, report)

    def write_dev_items(self, items: Iterable[PilotItem]) -> Path:
        """Write the items of the owner's dev draw, as the annotator sees them."""
        return self._dev.write_lines(DEV_ITEMS_FILE_NAME, items)

    def write_dev_draw(self, draw: Iterable[DevStratum]) -> Path:
        """Write the owner's dev draw: each pair id with its half, in the order shown.

        One file holds both, so the ids that the pilot export leaves out and the key of the
        halves are written together or not at all.
        """
        return self._dev.write_lines(DEV_IDS_FILE_NAME, draw)

    def write_dev_report(self, report: DevReport) -> Path:
        """Write the counts of the dev draw as JSON."""
        return self._write_report(DEV_REPORT_FILE_NAME, report)

    def read_dev_draw_ids(self) -> frozenset[str] | None:
        """The pair ids of the owner's dev draw, or None when no dev draw was made."""
        draw = self.read_dev_draw()
        return None if draw is None else frozenset(stratum.pair_id for stratum in draw)

    def read_dev_draw(self) -> tuple[DevStratum, ...] | None:
        """The owner's dev draw as it was shown, with the half of each pair, or None if none."""
        return self._dev.read_lines(DEV_IDS_FILE_NAME, DevStratum)

    def _write_report(self, file_name: str, report: BaseModel) -> Path:
        path = self._report_dir / file_name
        path.parent.mkdir(parents=True, exist_ok=True)
        with atomic_destination(path) as temporary:
            temporary.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return path
