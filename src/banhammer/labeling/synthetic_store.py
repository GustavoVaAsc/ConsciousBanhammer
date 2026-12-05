"""Reads and writes the files of the synthetic check in one private directory."""

from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from banhammer.core.text import clip
from banhammer.labeling.constants import (
    SYNTHETIC_CHECK_METRICS_FILE_NAME,
    SYNTHETIC_DROPPED_FILE_NAME,
    SYNTHETIC_EXAMPLES_FILE_NAME,
    SYNTHETIC_KEPT_FILE_NAME,
)
from banhammer.labeling.errors import SyntheticExampleError
from banhammer.labeling.private_directory import PrivateDirectory
from banhammer.labeling.synthetic_records import (
    DroppedExample,
    SyntheticCheckReport,
    SyntheticExample,
)


class SyntheticStore:
    """The files of the synthetic check in one directory, which is private (`PrivateDirectory`).

    The owner's examples are read from `synthetic_examples.jsonl`; the kept examples are written
    to `synthetic_kept.jsonl`, in the same format and the order of the input, the dropped ids to
    `synthetic_dropped.jsonl` and the metrics to `synthetic_check_metrics.json`, last, so their
    presence means the other two were written in full. The directory is made 0700 on every write
    and each file 0600, a link anywhere on the path is refused, and so is a file that is a link,
    because the examples are private (H14). A file is split into lines at the newline character
    only, never at the other line boundaries of `str.splitlines` (U+2028, U+0085), which JSON
    allows inside a string. A file that does not parse, or names an example twice, is never
    returned; the errors give line numbers, counts and the reason of the first, never message
    text (H12). The kept file may be empty.
    """

    def __init__(self, directory: Path) -> None:
        """Remember the directory; it is created on the first write."""
        self._directory = directory
        self._private = PrivateDirectory(directory)

    def read_examples(self) -> tuple[SyntheticExample, ...]:
        """The owner's synthetic examples, in file order.

        Raises:
            SyntheticExampleError: The file is missing, a line is not a valid example, or an
                example id is used twice.
            PilotDirectoryError: The directory or the file is, or sits behind, a symbolic link.
        """
        return self._read_examples(SYNTHETIC_EXAMPLES_FILE_NAME)

    def write_kept(self, examples: Sequence[SyntheticExample]) -> Path:
        """Write the kept examples as JSON Lines, one per line in the order given."""
        return self._private.write_lines(SYNTHETIC_KEPT_FILE_NAME, examples)

    def read_kept(self) -> tuple[SyntheticExample, ...]:
        """The kept examples, in file order.

        Raises:
            SyntheticExampleError: The file is missing, a line is not a valid example, or an
                example id is used twice.
            PilotDirectoryError: The directory or the file is, or sits behind, a symbolic link.
        """
        return self._read_examples(SYNTHETIC_KEPT_FILE_NAME)

    def write_dropped(self, dropped: Sequence[DroppedExample]) -> Path:
        """Write the dropped examples, ids and reasons only, as JSON Lines."""
        return self._private.write_lines(SYNTHETIC_DROPPED_FILE_NAME, dropped)

    def read_dropped(self) -> tuple[DroppedExample, ...]:
        """The dropped examples, in file order.

        Raises:
            SyntheticExampleError: The file is missing.
        """
        lines = self._lines(SYNTHETIC_DROPPED_FILE_NAME)
        return tuple(DroppedExample.model_validate_json(line) for line in lines)

    def write_metrics(self, report: SyntheticCheckReport) -> Path:
        """Write the metrics as JSON."""
        return self._private.write_text(
            SYNTHETIC_CHECK_METRICS_FILE_NAME, report.model_dump_json(indent=2) + "\n"
        )

    def read_metrics(self) -> SyntheticCheckReport:
        """Read the metrics back.

        Raises:
            SyntheticExampleError: The file is missing.
        """
        return SyntheticCheckReport.model_validate_json(
            self._text(SYNTHETIC_CHECK_METRICS_FILE_NAME)
        )

    def _text(self, name: str) -> str:
        text = self._private.read_text(name)
        if text is None:
            message = f"{self._directory / name}: the file does not exist"
            raise SyntheticExampleError(message)
        return text

    def _lines(self, name: str) -> list[str]:
        lines = self._text(name).split("\n")
        if lines and not lines[-1]:
            lines.pop()
        return lines

    def _read_examples(self, name: str) -> tuple[SyntheticExample, ...]:
        path = self._directory / name
        examples = self._parse(path, self._lines(name))
        repeated = sorted(
            example_id
            for example_id, count in Counter(item.example_id for item in examples).items()
            if count > 1
        )
        if repeated:
            message = f"{path}: {len(repeated)} example id(s) are used more than once"
            raise SyntheticExampleError(message)
        return examples

    @staticmethod
    def _parse(path: Path, lines: Sequence[str]) -> tuple[SyntheticExample, ...]:
        examples: list[SyntheticExample] = []
        failures: list[str] = []
        for number, line in enumerate(lines, start=1):
            try:
                examples.append(SyntheticExample.model_validate_json(line))
            except ValidationError as error:
                first = error.errors(include_input=False, include_url=False)[0]
                failures.append(f"line {number}: {clip(str(first['loc']))}: {first['msg']}")
        if failures:
            message = f"{path}: {len(failures)} line(s) are not valid examples; first {failures[0]}"
            raise SyntheticExampleError(message)
        return tuple(examples)
