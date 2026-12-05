"""Stage "training_data_build": the training examples of every fold from pairs and labels."""

import logging
from pathlib import Path

from banhammer.core.atomic_write import atomic_destination
from banhammer.models import TrainingDataStore
from banhammer.training_data.builder import TrainingDataBuilder
from banhammer.training_data.constants import TRAINING_DATA_REPORT_FILE_NAME
from banhammer.training_data.records import TrainingDataReport
from banhammer.training_data.sources import TrainingDataSources

logger = logging.getLogger(__name__)


class TrainingDataStage:
    """Reads the artifacts, builds the training data and writes them with their report.

    The two JSONL files hold message text and are private DVC data (H14); the report holds
    counts only. The report is written last, so its presence means the data were written whole.
    """

    def __init__(
        self,
        sources: TrainingDataSources,
        builder: TrainingDataBuilder,
        store: TrainingDataStore,
        directory: Path,
    ) -> None:
        """Read from `sources`, build with `builder` and write the files into `directory`."""
        self._sources = sources
        self._builder = builder
        self._store = store
        self._directory = directory

    def run(self) -> TrainingDataReport:
        """Build and write the training data; return the report that was written.

        Raises:
            TrainingDataBuildError: An input is missing or inconsistent, or the rows leak.
        """
        build = self._builder.build(self._sources.read())
        self._store.write(build.data, self._directory)
        with atomic_destination(self._directory / TRAINING_DATA_REPORT_FILE_NAME) as temporary:
            temporary.write_text(build.report.model_dump_json(indent=2) + "\n", encoding="utf-8")
        logger.info(
            "wrote %d training rows of %d pairs to %s; %d left out",
            build.report.rows,
            build.report.pairs,
            self._directory,
            sum(count.rows for count in build.report.left_out.values()),
        )
        return build.report
