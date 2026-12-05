import pytest
from pydantic import ValidationError

from banhammer.core.constants import Verdict
from banhammer.models.constants import ExampleRole
from banhammer.models.errors import TrainingDataError
from banhammer.models.records import RuleItem
from banhammer.models.training_records import RuleEntry, RulesetDefinition, TrainingData
from models_training import example, ruleset


def test_an_example_on_the_grid_with_its_rules_is_valid() -> None:
    item = example(verdict=Verdict.V2, severity=3, rule_ids=("r1-0", "r1-1"))
    assert item.rule_ids == ("r1-0", "r1-1")
    assert item.weight == 1.0


def test_the_weight_is_the_inverse_of_the_inclusion_probability() -> None:
    assert example(inclusion_probability=0.25).weight == 4.0


@pytest.mark.parametrize("probability", [0.0, -0.1, 1.5])
def test_an_inclusion_probability_is_in_the_open_closed_unit_interval(probability: float) -> None:
    with pytest.raises(ValidationError):
        example(inclusion_probability=probability)


@pytest.mark.parametrize(
    ("verdict", "severity"),
    [(Verdict.V0, 1), (Verdict.V1, 0), (Verdict.V1, 3), (Verdict.V2, 0), (Verdict.V3, 0)],
)
def test_a_pair_off_the_valid_grid_is_rejected(verdict: Verdict, severity: int) -> None:
    with pytest.raises(ValidationError, match="grid"):
        example(verdict=verdict, severity=severity, rule_ids=("r1-0",))


def test_v0_cites_no_rule_and_every_other_verdict_cites_one_or_more() -> None:
    with pytest.raises(ValidationError, match="cites"):
        example(verdict=Verdict.V0, severity=0, rule_ids=("r1-0",))
    with pytest.raises(ValidationError, match="cites"):
        example(verdict=Verdict.V1, severity=1, rule_ids=())


def test_a_rule_cited_twice_is_rejected() -> None:
    with pytest.raises(ValidationError, match="twice"):
        example(rule_ids=("r1-0", "r1-0"))


def test_a_held_out_ruleset_is_only_in_a_test_row() -> None:
    with pytest.raises(ValidationError, match="held out"):
        example(role=ExampleRole.TRAIN, ruleset_heldout=True)
    assert example(role=ExampleRole.TEST, ruleset_heldout=True).ruleset_heldout


def test_a_ruleset_needs_rules_with_distinct_ids() -> None:
    with pytest.raises(ValidationError):
        RulesetDefinition(ruleset_id="r1", rules=())
    entry = RuleEntry(rule_id="a", item=RuleItem(text="x"))
    with pytest.raises(ValidationError, match="distinct"):
        RulesetDefinition(ruleset_id="r1", rules=(entry, entry))


def two_fold_data() -> TrainingData:
    return TrainingData(
        rulesets=(ruleset("r1"), ruleset("r2")),
        examples=(
            example("r1-a", "r1", 1, ExampleRole.TEST, "c1", ruleset_heldout=True),
            example("r2-a", "r2", 1, ExampleRole.TRAIN, "c2"),
            example("r1-a", "r1", 2, ExampleRole.TRAIN, "c1"),
            example("r2-a", "r2", 2, ExampleRole.TEST, "c2", ruleset_heldout=True),
        ),
    )


def test_a_fold_splits_into_train_and_test_rows_and_lists_its_rulesets() -> None:
    data = two_fold_data()
    fold = data.fold(1)
    assert [item.pair_id for item in fold.train] == ["r2-a"]
    assert [item.pair_id for item in fold.test] == ["r1-a"]
    assert set(fold.rulesets) == {"r1", "r2"}
    assert data.folds == (1, 2)


def test_an_unknown_fold_has_no_data() -> None:
    with pytest.raises(TrainingDataError, match="fold 9"):
        two_fold_data().fold(9)


def test_a_fold_without_training_rows_has_no_data() -> None:
    data = TrainingData(
        rulesets=(ruleset("r1"),),
        examples=(example("r1-a", "r1", 1, ExampleRole.TEST, "c1"),),
    )
    with pytest.raises(TrainingDataError, match="no training rows"):
        data.fold(1)


def test_an_example_of_an_unknown_ruleset_is_rejected() -> None:
    with pytest.raises(ValidationError, match="unknown ruleset"):
        TrainingData(rulesets=(ruleset("r1"),), examples=(example("x-a", "x"),))


def test_a_cited_rule_the_ruleset_does_not_have_is_rejected() -> None:
    with pytest.raises(ValidationError, match="not a rule"):
        TrainingData(rulesets=(ruleset("r1"),), examples=(example(rule_ids=("r1-9",)),))


def test_a_pair_has_one_row_per_fold() -> None:
    with pytest.raises(ValidationError, match="repeated"):
        TrainingData(
            rulesets=(ruleset("r1"),),
            examples=(example("r1-a", "r1", 1), example("r1-a", "r1", 1, channel_id="c9")),
        )


def test_a_channel_in_the_train_and_the_test_rows_of_a_fold_is_a_leak() -> None:
    with pytest.raises(ValidationError, match="channel"):
        TrainingData(
            rulesets=(ruleset("r1"), ruleset("r2")),
            examples=(
                example("r1-a", "r1", 1, ExampleRole.TEST, "c1"),
                example("r2-b", "r2", 1, ExampleRole.TRAIN, "c1"),
            ),
        )


def test_a_ruleset_held_out_in_a_fold_in_its_train_rows_is_a_leak() -> None:
    with pytest.raises(ValidationError, match="held out"):
        TrainingData(
            rulesets=(ruleset("r1"),),
            examples=(
                example("r1-a", "r1", 1, ExampleRole.TEST, "c1", ruleset_heldout=True),
                example("r1-b", "r1", 1, ExampleRole.TRAIN, "c2"),
            ),
        )


def test_an_id_in_a_validator_message_is_clipped() -> None:
    huge = "p" * 5000
    with pytest.raises(ValidationError) as caught:
        example(huge, verdict=Verdict.V1, severity=0, rule_ids=("r1-0",))
    message = caught.value.errors(include_input=False)[0]["msg"]
    assert huge not in message
    assert len(message) < 300
    assert "..." in message


def test_an_unknown_ruleset_id_in_the_data_error_is_clipped() -> None:
    huge = "r" * 5000
    with pytest.raises(ValidationError) as caught:
        TrainingData(
            rulesets=(ruleset("r1"),), examples=(example(ruleset_id=huge, rule_ids=("r1-0",)),)
        )
    message = caught.value.errors(include_input=False)[0]["msg"]
    assert huge not in message
    assert len(message) < 400


def test_all_data_takes_every_pair_once_as_a_training_row_with_no_test_rows() -> None:
    fold = two_fold_data().all_data()
    assert [item.pair_id for item in fold.train] == ["r1-a", "r2-a"]
    assert fold.test == ()
    assert {item.role for item in fold.train} == {ExampleRole.TRAIN}
    assert not any(item.ruleset_heldout for item in fold.train)
    assert set(fold.rulesets) == {"r1", "r2"}


def test_all_data_keeps_a_training_only_pair_that_has_one_row_per_fold_once() -> None:
    rows = tuple(example("r1-s", "r1", fold, ExampleRole.TRAIN, "c1") for fold in (1, 2, 3))
    data = TrainingData(rulesets=(ruleset("r1"),), examples=rows)
    assert [item.pair_id for item in data.all_data().train] == ["r1-s"]


def test_all_data_refuses_a_pair_whose_rows_disagree_beyond_fold_and_role() -> None:
    data = TrainingData(
        rulesets=(ruleset("r1"),),
        examples=(
            example("r1-a", "r1", 1, ExampleRole.TRAIN, "c1", severity=1),
            example("r1-a", "r1", 2, ExampleRole.TEST, "c1", severity=2),
        ),
    )
    with pytest.raises(TrainingDataError, match="differ between folds"):
        data.all_data()
