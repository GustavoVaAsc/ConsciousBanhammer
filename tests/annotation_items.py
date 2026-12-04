from datetime import UTC, datetime, timedelta

from banhammer.annotation import LabelForm
from banhammer.core.constants import Verdict
from banhammer.core.records import HumanVerdictLabel
from banhammer.labeling import PilotItem, PilotRule

START = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)


def make_rule(number: int, *, discretion: bool = False) -> PilotRule:
    return PilotRule(
        rule_id=f"rs-{number}",
        text=f"placeholder rule text {number}",
        scope="placeholder scope" if number == 1 else None,
        exceptions="placeholder exception" if number == 1 else None,
        sanction_hint=None,
        discretion_flag=discretion,
    )


def make_item(
    pair_id: str,
    *,
    rules: int = 3,
    parent: str | None = "placeholder parent",
    invocation: str | None = None,
) -> PilotItem:
    return PilotItem(
        pair_id=pair_id,
        ruleset_id="rs",
        rules=tuple(make_rule(number) for number in range(1, rules + 1)),
        parent=parent,
        message=f"placeholder message of {pair_id}",
        invocation=invocation,
    )


def make_label(
    pair_id: str,
    *,
    verdict: Verdict | None = Verdict.V1,
    severity: int | None = 1,
    rule_ids: tuple[str, ...] = ("rs-1",),
    minutes: int = 0,
) -> HumanVerdictLabel:
    return HumanVerdictLabel(
        pair_id=pair_id,
        verdict=verdict,
        severity=severity,
        rule_ids=rule_ids,
        discretion_used=False,
        skipped=verdict is None,
        labelled_at=START + timedelta(minutes=minutes),
        annotator="annotator-a",
    )


def violation_form(
    *, severity: int = 1, primary: int = 1, others: tuple[int, ...] = ()
) -> LabelForm:
    return LabelForm(
        verdict="V1",
        severity=severity,
        primary_rule=primary,
        other_rules=others,
        discretion_used=False,
        cannot_judge=False,
    )


def pass_form() -> LabelForm:
    return LabelForm(
        verdict="V0",
        severity=0,
        primary_rule=None,
        other_rules=(),
        discretion_used=True,
        cannot_judge=False,
    )
