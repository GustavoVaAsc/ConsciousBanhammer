import pytest
from pydantic import ValidationError

from banhammer.core.constants import Verdict
from banhammer.labeling import DroppedExample, PanelOutcome, ScreenReason
from synthetic_double import example


def test_the_ruleset_id_is_the_stem_of_the_ruleset_file() -> None:
    assert example(ruleset="elpais-comments").ruleset_id == "elpais-comments"


@pytest.mark.parametrize(
    ("verdict", "severity"),
    [(Verdict.V2, 1), (Verdict.V2, 3), (Verdict.V3, 1), (Verdict.V3, 3)],
)
def test_a_violation_on_the_valid_grid_is_accepted(verdict: Verdict, severity: int) -> None:
    assert example(verdict=verdict, severity=severity).target_severity == severity


@pytest.mark.parametrize(
    "changes",
    [
        {"target_verdict": "V0", "target_severity": 0},
        {"target_verdict": "V1", "target_severity": 3},
        {"target_verdict": "V3", "target_severity": 4},
        {"example_id": "B 1"},
        {"parent": ""},
        {"message": ""},
        {"message": "  \n\t"},
        {"parent": "   "},
        {"rationale": " "},
        {"language": "fr"},
        {"unknown": 1},
    ],
)
def test_an_example_off_the_grid_or_malformed_is_refused(changes: dict[str, object]) -> None:
    values = example().model_dump(mode="json") | changes
    with pytest.raises(ValidationError):
        type(example()).model_validate(values)


def test_a_missing_parent_key_is_refused_but_a_null_parent_is_accepted() -> None:
    values = example().model_dump(mode="json")
    assert type(example()).model_validate(values).parent is None
    del values["parent"]
    with pytest.raises(ValidationError):
        type(example()).model_validate(values)


def test_a_text_with_blanks_around_it_is_kept_as_it_is() -> None:
    assert example(message="  padded  ").message == "  padded  "


def test_a_dropped_example_is_either_screened_out_or_has_an_outcome_of_each_model() -> None:
    agreed = PanelOutcome.AGREED
    DroppedExample(example_id="a", screened=ScreenReason.MINOR_EXCLUDED, lead=None, second=None)
    DroppedExample(example_id="a", screened=None, lead=agreed, second=agreed)
    for screened, lead, second in (
        (None, None, None),
        (ScreenReason.MINOR_EXCLUDED, agreed, agreed),
        (None, agreed, None),
    ):
        with pytest.raises(ValidationError):
            DroppedExample(example_id="a", screened=screened, lead=lead, second=second)
