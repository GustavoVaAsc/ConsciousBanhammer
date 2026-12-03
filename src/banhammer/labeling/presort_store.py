"""Writes the artifacts of the presort: the sorted queue and the metrics file."""

from collections.abc import Sequence
from pathlib import Path

from banhammer.core.atomic_write import atomic_destination
from banhammer.labeling.constants import PRESORT_METRICS_FILE_NAME, PRESORT_QUEUE_FILE_NAME
from banhammer.labeling.presort_item import PresortedItem
from banhammer.labeling.presort_metrics import PresortMetrics


class PresortStore:
    """The two output directories of the presort, one file in each, written atomically.

    The sorted queue goes beside the decisions it is read with (`rules.review_dir`) and holds
    rule text, which is public; the metrics hold numbers only and go with the rules artifacts.
    """

    def __init__(self, queue_directory: Path, metrics_directory: Path) -> None:
        """Remember both directories; each is created on the first write."""
        self._queue_directory = queue_directory
        self._metrics_directory = metrics_directory

    def write_queue(self, items: Sequence[PresortedItem]) -> Path:
        """Write the sorted queue as JSON Lines, one pair per line, the first to read first."""
        path = self._path(self._queue_directory, PRESORT_QUEUE_FILE_NAME)
        with atomic_destination(path) as temporary:
            temporary.write_text(
                "".join(f"{item.model_dump_json()}\n" for item in items), encoding="utf-8"
            )
        return path

    def write_metrics(self, metrics: PresortMetrics) -> Path:
        """Write the metrics as JSON."""
        path = self._path(self._metrics_directory, PRESORT_METRICS_FILE_NAME)
        with atomic_destination(path) as temporary:
            temporary.write_text(metrics.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return path

    @staticmethod
    def _path(directory: Path, name: str) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        return directory / name
