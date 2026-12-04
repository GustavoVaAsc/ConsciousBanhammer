"""Reading and writing the training examples and rulesets as two JSON-lines files."""

from pathlib import Path

from pydantic import ValidationError

from banhammer.core.atomic_write import atomic_destination
from banhammer.models.constants import EXAMPLES_FILE_NAME, RULESETS_FILE_NAME
from banhammer.models.errors import TrainingDataError
from banhammer.models.records import ModelsRecord
from banhammer.models.training_records import RulesetDefinition, TrainingData, TrainingExample


class TrainingDataStore:
    """One file of rulesets and one of examples in a directory, one record per line.

    The files hold message text, so they belong to the DVC-tracked data and never to git
    (H14). Errors name the file and the line number and never quote a line (H12).
    """

    def write(self, data: TrainingData, directory: Path) -> None:
        """Write both files into `directory`, which is created if it does not exist."""
        directory.mkdir(parents=True, exist_ok=True)
        self._write_lines(directory / RULESETS_FILE_NAME, data.rulesets)
        self._write_lines(directory / EXAMPLES_FILE_NAME, data.examples)

    def read(self, directory: Path) -> TrainingData:
        """The data of `directory`, validated as a whole.

        Raises:
            TrainingDataError: A file is missing or unreadable, a line is not a valid record, or
                the records contradict each other (the first reason is named).
        """
        rulesets = self._read_lines(directory / RULESETS_FILE_NAME, RulesetDefinition)
        examples = self._read_lines(directory / EXAMPLES_FILE_NAME, TrainingExample)
        try:
            return TrainingData(rulesets=rulesets, examples=examples)
        except ValidationError as error:
            first = error.errors(include_input=False, include_url=False)[0]["msg"]
            message = f"{directory}: the records are inconsistent ({error.error_count()}): {first}"
            raise TrainingDataError(message) from None

    @staticmethod
    def _write_lines(path: Path, records: tuple[ModelsRecord, ...]) -> None:
        with atomic_destination(path) as temporary:
            temporary.write_text(
                "".join(record.model_dump_json() + "\n" for record in records), encoding="utf-8"
            )

    @staticmethod
    def _read_lines[RecordT: ModelsRecord](path: Path, model: type[RecordT]) -> tuple[RecordT, ...]:
        try:
            lines = path.read_bytes().split(b"\n")
        except OSError as error:
            message = f"{path}: cannot be read: {error.strerror}"
            raise TrainingDataError(message) from None
        records: list[RecordT] = []
        for number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                records.append(model.model_validate_json(line.decode("utf-8")))
            except UnicodeDecodeError:
                message = f"{path}: line {number} is not valid UTF-8"
                raise TrainingDataError(message) from None
            except ValidationError as error:
                message = f"{path}: line {number} is not a valid record ({error.error_count()})"
                raise TrainingDataError(message) from None
        return tuple(records)
