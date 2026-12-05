"""Reading and writing the training examples and rulesets as two JSON-lines files."""

import hashlib
from pathlib import Path

from pydantic import ValidationError

from banhammer.core.atomic_write import atomic_destination
from banhammer.models.constants import EXAMPLES_FILE_NAME, RULESETS_FILE_NAME
from banhammer.models.errors import TrainingDataError
from banhammer.models.records import ModelsRecord
from banhammer.models.training_records import RulesetDefinition, TrainingData, TrainingExample


class TrainingDataDigest(ModelsRecord):
    """The sha256 of the rulesets file and of the examples file: the data a model was trained on."""

    rulesets_sha256: str
    examples_sha256: str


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
        return self.read_with_digest(directory)[0]

    def read_with_digest(self, directory: Path) -> tuple[TrainingData, TrainingDataDigest]:
        """The data of `directory` and the sha256 of the two files' bytes it was parsed from.

        Each file is read once and both the records and the digest come from those bytes, so the
        digest cannot describe a file that changed after it was read.

        Raises:
            TrainingDataError: As for `read`.
        """
        rulesets_path = directory / RULESETS_FILE_NAME
        examples_path = directory / EXAMPLES_FILE_NAME
        rulesets_bytes = self._load(rulesets_path)
        examples_bytes = self._load(examples_path)
        rulesets = self._parse(rulesets_path, rulesets_bytes, RulesetDefinition)
        examples = self._parse(examples_path, examples_bytes, TrainingExample)
        try:
            data = TrainingData(rulesets=rulesets, examples=examples)
        except ValidationError as error:
            first = error.errors(include_input=False, include_url=False)[0]["msg"]
            message = f"{directory}: the records are inconsistent ({error.error_count()}): {first}"
            raise TrainingDataError(message) from None
        digest = TrainingDataDigest(
            rulesets_sha256=hashlib.sha256(rulesets_bytes).hexdigest(),
            examples_sha256=hashlib.sha256(examples_bytes).hexdigest(),
        )
        return data, digest

    @staticmethod
    def _load(path: Path) -> bytes:
        try:
            return path.read_bytes()
        except OSError as error:
            message = f"{path}: cannot be read: {error.strerror}"
            raise TrainingDataError(message) from None

    @staticmethod
    def _write_lines(path: Path, records: tuple[ModelsRecord, ...]) -> None:
        with atomic_destination(path) as temporary:
            temporary.write_text(
                "".join(record.model_dump_json() + "\n" for record in records), encoding="utf-8"
            )

    @staticmethod
    def _parse[RecordT: ModelsRecord](
        path: Path, raw: bytes, model: type[RecordT]
    ) -> tuple[RecordT, ...]:
        records: list[RecordT] = []
        for number, line in enumerate(raw.split(b"\n"), start=1):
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
