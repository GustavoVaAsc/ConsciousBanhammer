"""Records shared by subpackages: the human verdict label and the reader that resolves it.

`HumanVerdictLabel` is written by `annotation` and read by `labeling` (the calibration gate), and
`labeling` cannot import `annotation`, so the record lives here. It holds ids and the label only,
never message text, because the file of labels is tracked by git (H14).
"""

from collections.abc import Iterable
from pathlib import Path
from typing import Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError, model_validator

from banhammer.core.constants import ANNOTATOR_PATTERN, Verdict
from banhammer.core.errors import HumanLabelFileError


class HumanVerdictLabel(BaseModel):
    """One human label of a pair: verdict, severity, cited rule ids (primary first), discretion.

    A record with `skipped` true is the annotator's "can't judge": the text is broken, in a
    language the annotator cannot read, or lacks context the item does not give. It carries no
    label at all and the calibration gate excludes it. Doubt is not a reason to skip: the
    Verdict Standard labels it V0 with `discretion_used`, and that label counts. A record that
    is not skipped is a full label: the pair lies on the valid grid (D7), V0 cites no rule and
    any other verdict cites at least one, without repeats. `annotator` is a pseudonym, because
    the file of labels is tracked by git.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    pair_id: str = Field(min_length=1)
    verdict: Verdict | None
    severity: int | None
    rule_ids: tuple[str, ...]
    discretion_used: bool
    skipped: bool
    labelled_at: AwareDatetime
    annotator: str = Field(pattern=ANNOTATOR_PATTERN)

    @model_validator(mode="after")
    def _label_is_consistent(self) -> Self:
        if len(set(self.rule_ids)) != len(self.rule_ids):
            message = f"{self.pair_id}: rule_ids repeat an id"
            raise ValueError(message)
        if self.skipped != (self.verdict is None):
            message = f"{self.pair_id}: a record has a verdict exactly when it is not skipped"
            raise ValueError(message)
        if self.verdict is None:
            self._require_empty_label()
        else:
            self._require_full_label(self.verdict)
        return self

    def _require_empty_label(self) -> None:
        if self.severity is not None or self.rule_ids or self.discretion_used:
            message = f"{self.pair_id}: a skipped record has no other label field"
            raise ValueError(message)

    def _require_full_label(self, verdict: Verdict) -> None:
        if self.severity is None or not verdict.admits(self.severity):
            message = f"{self.pair_id}: severity is off the valid grid of {verdict.value} (D7)"
            raise ValueError(message)
        if bool(self.rule_ids) == (verdict is Verdict.V0):
            message = f"{self.pair_id}: V0 cites no rule and any other verdict cites one or more"
            raise ValueError(message)


class HumanLabelReader:
    """Reads a file of `HumanVerdictLabel` lines and resolves the records that supersede others."""

    def read_all(self, path: Path) -> tuple[HumanVerdictLabel, ...]:
        """Every record of the file in file order; an absent file has none.

        Raises:
            HumanLabelFileError: A line is not valid UTF-8 or not a valid record. The message
                names the line number and never quotes the line.
        """
        if not path.exists():
            return ()
        lines = path.read_bytes().split(b"\n")
        return tuple(
            self._parse(path, number, line)
            for number, line in enumerate(lines, start=1)
            if line.strip()
        )

    def resolve(self, records: Iterable[HumanVerdictLabel]) -> dict[str, HumanVerdictLabel]:
        """The record in force per pair: the last one written. Keys follow the last write."""
        latest: dict[str, HumanVerdictLabel] = {}
        for record in records:
            latest.pop(record.pair_id, None)
            latest[record.pair_id] = record
        return latest

    def read_resolved(self, path: Path) -> dict[str, HumanVerdictLabel]:
        """The records in force of the file at `path`."""
        return self.resolve(self.read_all(path))

    @staticmethod
    def _parse(path: Path, number: int, line: bytes) -> HumanVerdictLabel:
        try:
            return HumanVerdictLabel.model_validate_json(line.decode("utf-8"))
        except UnicodeDecodeError:
            message = f"{path}: line {number} is not valid UTF-8"
            raise HumanLabelFileError(message) from None
        except ValidationError as error:
            count = error.error_count()
            message = f"{path}: line {number} is not a valid human label ({count} errors)"
            raise HumanLabelFileError(message) from None
