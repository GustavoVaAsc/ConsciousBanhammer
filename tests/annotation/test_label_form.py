from datetime import datetime

import pytest

from annotation_items import START, make_item, pass_form, violation_form
from banhammer.annotation import InvalidLabelFormError, LabelBuilder, LabelForm
from banhammer.core.constants import Verdict


def fixed_clock() -> datetime:
    return START


def builder() -> LabelBuilder:
    return LabelBuilder("annotator-a", fixed_clock)


def cannot_judge_form(**changes: object) -> LabelForm:
    blank = LabelForm(
        verdict=None,
        severity=None,
        primary_rule=None,
        other_rules=(),
        discretion_used=False,
        cannot_judge=True,
    )
    return blank.model_copy(update=changes)


def test_a_violation_cites_the_primary_rule_first_then_the_others() -> None:
    label = builder().build(make_item("p"), violation_form(severity=2, primary=3, others=(1, 2)))
    assert label.verdict is Verdict.V1
    assert label.severity == 2
    assert label.rule_ids == ("rs-3", "rs-1", "rs-2")
    assert label.annotator == "annotator-a"
    assert label.labelled_at == START
    assert not label.skipped


def test_the_primary_rule_repeated_among_the_others_is_cited_once() -> None:
    label = builder().build(make_item("p"), violation_form(primary=2, others=(2, 1)))
    assert label.rule_ids == ("rs-2", "rs-1")


def test_a_pass_cites_no_rule_and_keeps_discretion() -> None:
    label = builder().build(make_item("p"), pass_form())
    assert (label.verdict, label.severity, label.rule_ids) == (Verdict.V0, 0, ())
    assert label.discretion_used
    assert not label.skipped


def test_cannot_judge_with_nothing_else_saves_an_empty_skipped_record() -> None:
    label = builder().build(make_item("p"), cannot_judge_form())
    assert label.skipped
    assert label.verdict is None
    assert label.rule_ids == ()
    assert not label.discretion_used


@pytest.mark.parametrize(
    "changes",
    [
        {"verdict": "V0"},
        {"severity": 1},
        {"primary_rule": 1},
        {"other_rules": (2,)},
        {"discretion_used": True},
    ],
)
def test_cannot_judge_with_any_other_field_set_is_refused(changes: dict[str, object]) -> None:
    with pytest.raises(InvalidLabelFormError, match="records no label"):
        builder().build(make_item("p"), cannot_judge_form(**changes))


@pytest.mark.parametrize(
    ("form", "fragment"),
    [
        (violation_form().model_copy(update={"verdict": None}), "Choose a verdict"),
        (violation_form().model_copy(update={"verdict": "V9"}), "one of V0"),
        (violation_form().model_copy(update={"severity": None}), "severity"),
        (violation_form(severity=3), r"V1 admits severity \[1, 2\]"),
        (violation_form().model_copy(update={"verdict": "V0"}), r"V0 admits severity \[0\]"),
        (violation_form().model_copy(update={"primary_rule": None}), "needs a primary rule"),
        (
            violation_form().model_copy(update={"primary_rule": None, "other_rules": (2,)}),
            "primary rule before",
        ),
        (violation_form(primary=4), "1 to 3"),
        (violation_form(primary=0), "1 to 3"),
        (violation_form(others=(7,)), "1 to 3"),
    ],
)
def test_an_invalid_form_says_what_to_fix_and_builds_nothing(
    form: LabelForm, fragment: str
) -> None:
    with pytest.raises(InvalidLabelFormError, match=fragment):
        builder().build(make_item("p"), form)


def test_a_pass_with_rules_is_refused() -> None:
    form = pass_form().model_copy(update={"primary_rule": 1})
    with pytest.raises(InvalidLabelFormError, match="V0 cites no rule"):
        builder().build(make_item("p"), form)


def test_a_record_the_model_refuses_becomes_a_form_error_not_a_crash() -> None:
    bad_annotator = LabelBuilder("Not A Pseudonym", fixed_clock)
    with pytest.raises(InvalidLabelFormError, match="valid label") as caught:
        bad_annotator.build(make_item("p"), pass_form())
    assert "Not A Pseudonym" not in str(caught.value)


def test_the_clock_is_read_for_each_record() -> None:
    ticks = iter([START, START.replace(minute=1)])
    stamped = LabelBuilder("annotator-a", lambda: next(ticks))
    first = stamped.build(make_item("p"), pass_form())
    second = stamped.build(make_item("p"), pass_form())
    assert second.labelled_at > first.labelled_at
