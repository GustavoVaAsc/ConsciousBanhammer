import pytest

from banhammer.core.constants import Verdict
from banhammer.labeling import CheckedExample, PanelOutcome, check_example
from synthetic_double import example, label

V2 = Verdict.V2
V3 = Verdict.V3
TARGET = ("alpha-01",)


def checked(
    lead: tuple[Verdict, int, tuple[str, ...]] | None,
    second: tuple[Verdict, int, tuple[str, ...]] | None,
) -> CheckedExample:
    return check_example(example(), label("b01-001", lead, second))


def test_both_models_giving_the_verdict_and_citing_the_rule_keep_the_example() -> None:
    result = checked((V2, 2, TARGET), (V2, 2, TARGET))
    assert (result.lead, result.second) == (PanelOutcome.AGREED, PanelOutcome.AGREED)
    assert result.kept
    assert result.drop_reason is None


def test_the_severity_of_the_models_is_not_compared() -> None:
    assert checked((V2, 1, TARGET), (V2, 3, TARGET)).kept


def test_the_rule_may_be_one_of_several_cited_rules() -> None:
    assert checked((V2, 2, ("alpha-02", "alpha-01")), (V2, 2, ("alpha-01", "alpha-03"))).kept


@pytest.mark.parametrize("which", ["lead", "second"])
def test_a_verdict_other_than_the_target_from_either_model_drops_the_example(which: str) -> None:
    other = (V3, 3, TARGET)
    agreeing = (V2, 2, TARGET)
    result = checked(*((other, agreeing) if which == "lead" else (agreeing, other)))
    assert not result.kept
    assert result.drop_reason is PanelOutcome.VERDICT_MISMATCH
    assert getattr(result, which) is PanelOutcome.VERDICT_MISMATCH


@pytest.mark.parametrize("which", ["lead", "second"])
def test_the_right_verdict_without_the_rule_from_either_model_drops_the_example(
    which: str,
) -> None:
    other = (V2, 2, ("alpha-02",))
    agreeing = (V2, 2, TARGET)
    result = checked(*((other, agreeing) if which == "lead" else (agreeing, other)))
    assert not result.kept
    assert result.drop_reason is PanelOutcome.RULE_MISMATCH
    assert getattr(result, which) is PanelOutcome.RULE_MISMATCH


@pytest.mark.parametrize("which", ["lead", "second"])
def test_no_answer_from_either_model_drops_the_example(which: str) -> None:
    agreeing = (V2, 2, TARGET)
    result = checked(*((None, agreeing) if which == "lead" else (agreeing, None)))
    assert not result.kept
    assert result.drop_reason is PanelOutcome.NO_ANSWER
    assert getattr(result, which) is PanelOutcome.NO_ANSWER


def test_when_the_models_fail_differently_the_example_is_dropped_for_the_first_reason() -> None:
    assert checked((V3, 3, TARGET), None).drop_reason is PanelOutcome.NO_ANSWER
    assert checked((V3, 3, TARGET), (V2, 2, ("alpha-02",))).drop_reason is (
        PanelOutcome.VERDICT_MISMATCH
    )
