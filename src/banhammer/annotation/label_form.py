"""The annotator's form and the builder that turns it into a validated `HumanVerdictLabel`."""

from collections.abc import Callable
from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, ValidationError

from banhammer.annotation.constants import RULE_NUMBER_START
from banhammer.annotation.errors import InvalidLabelFormError
from banhammer.core.constants import Verdict
from banhammer.core.records import HumanVerdictLabel
from banhammer.labeling import PilotItem


class LabelForm(BaseModel):
    """What the annotator entered for one item. Rules are the numbers shown beside the ruleset.

    `primary_rule` is the first cited rule and `other_rules` the rest, in any order.
    `cannot_judge` records no label: it is for text that is broken or unreadable, or context the
    item lacks, never for doubt (doubt is V0 with `discretion_used`).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    verdict: str | None
    severity: int | None
    primary_rule: int | None
    other_rules: tuple[int, ...]
    discretion_used: bool
    cannot_judge: bool

    @property
    def is_blank(self) -> bool:
        """Whether no label field is set."""
        return (
            self.verdict is None
            and self.severity is None
            and self.primary_rule is None
            and not self.other_rules
            and not self.discretion_used
        )


def utc_now() -> datetime:
    """The current time, timezone-aware, for `labelled_at`."""
    return datetime.now(UTC)


class LabelBuilder:
    """Checks a form against its item and builds the record to save, or says what to fix."""

    def __init__(self, annotator: str, clock: Callable[[], datetime] = utc_now) -> None:
        """Take the annotator's pseudonym and the clock that stamps `labelled_at`."""
        self._annotator = annotator
        self._clock = clock

    def build(self, item: PilotItem, form: LabelForm) -> HumanVerdictLabel:
        """The record for `item` from `form`.

        Raises:
            InvalidLabelFormError: The form is incomplete or breaks the verdict standard's rules
                (the valid grid, no rule for V0, at least one rule otherwise, "can't judge"
                only with every other field empty).
        """
        try:
            return self._build(item, form)
        except ValidationError:
            message = "The form does not make a valid label; check every field."
            raise InvalidLabelFormError(message) from None

    def _build(self, item: PilotItem, form: LabelForm) -> HumanVerdictLabel:
        if form.cannot_judge:
            return self._cannot_judge(item, form)
        verdict = self._verdict(form)
        return HumanVerdictLabel(
            pair_id=item.pair_id,
            verdict=verdict,
            severity=self._severity(verdict, form),
            rule_ids=self._rule_ids(item, verdict, form),
            discretion_used=form.discretion_used,
            skipped=False,
            labelled_at=self._clock(),
            annotator=self._annotator,
        )

    def _cannot_judge(self, item: PilotItem, form: LabelForm) -> HumanVerdictLabel:
        if not form.is_blank:
            message = (
                "Can't judge records no label: clear the other fields, "
                "or untick it and label the item (doubt is V0 with discretion_used)."
            )
            raise InvalidLabelFormError(message)
        return HumanVerdictLabel(
            pair_id=item.pair_id,
            verdict=None,
            severity=None,
            rule_ids=(),
            discretion_used=False,
            skipped=True,
            labelled_at=self._clock(),
            annotator=self._annotator,
        )

    @staticmethod
    def _verdict(form: LabelForm) -> Verdict:
        if form.verdict is None:
            message = "Choose a verdict, or tick Can't judge."
            raise InvalidLabelFormError(message)
        try:
            return Verdict(form.verdict)
        except ValueError:
            message = "The verdict must be one of V0, V1, V2, V3."
            raise InvalidLabelFormError(message) from None

    @staticmethod
    def _severity(verdict: Verdict, form: LabelForm) -> int:
        allowed = sorted(verdict.valid_severities)
        if form.severity is None or not verdict.admits(form.severity):
            message = f"{verdict.value} admits severity {allowed} only (D7); choose one of them."
            raise InvalidLabelFormError(message)
        return form.severity

    def _rule_ids(self, item: PilotItem, verdict: Verdict, form: LabelForm) -> tuple[str, ...]:
        if form.primary_rule is None and form.other_rules:
            message = "Choose the primary rule before the other rules."
            raise InvalidLabelFormError(message)
        numbers = self._numbers(form)
        if verdict is Verdict.V0:
            if numbers:
                message = "V0 cites no rule: clear the rules."
                raise InvalidLabelFormError(message)
            return ()
        if not numbers:
            message = f"{verdict.value} needs a primary rule."
            raise InvalidLabelFormError(message)
        last = RULE_NUMBER_START + len(item.rules) - 1
        outside = [number for number in numbers if not RULE_NUMBER_START <= number <= last]
        if outside:
            message = f"Rule numbers must be {RULE_NUMBER_START} to {last}."
            raise InvalidLabelFormError(message)
        return tuple(item.rules[number - RULE_NUMBER_START].rule_id for number in numbers)

    @staticmethod
    def _numbers(form: LabelForm) -> tuple[int, ...]:
        primary = () if form.primary_rule is None else (form.primary_rule,)
        ordered = (*primary, *form.other_rules)
        return tuple(dict.fromkeys(ordered))
