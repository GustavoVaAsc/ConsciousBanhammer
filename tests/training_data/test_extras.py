import dataclasses

import pytest

from banhammer.core.constants import Language, Verdict
from banhammer.models import ExampleRole, MessageText
from banhammer.rules import Ruleset
from banhammer.training_data import (
    ExtraExample,
    LabelOrigin,
    TrainingDataBuild,
    TrainingDataBuildError,
)
from rule_corpus_builders import make_ruleset
from training_data_scenario import RULESET_FOLDS, FlagByText, build_inputs, make_builder

ROWS = 42


def extra(example_id: str = "one", ruleset_id: str = "beta", **changes: object) -> ExtraExample:
    values: dict[str, object] = {
        "example_id": example_id,
        "ruleset_id": ruleset_id,
        "language": Language.EN,
        "message": MessageText(text="<synthetic message>", parent="<synthetic parent>"),
        "verdict": Verdict.V2,
        "severity": 2,
        "rule_ids": (f"{ruleset_id}-01",),
    }
    return ExtraExample.model_validate(values | changes)


def build_with(
    *extras: ExtraExample, rulesets: tuple[Ruleset, ...] | None = None
) -> TrainingDataBuild:
    inputs = build_inputs()
    return make_builder().build(
        dataclasses.replace(
            inputs, extras=extras, rulesets=inputs.rulesets if rulesets is None else rulesets
        )
    )


def test_an_extra_example_is_a_training_row_in_every_fold_but_that_holding_its_ruleset_out() -> (
    None
):
    built = build_with(extra())
    rows = [item for item in built.data.examples if item.pair_id == "beta|synthetic-one"]
    assert sorted(item.fold for item in rows) == [
        fold for fold in RULESET_FOLDS.values() if fold != RULESET_FOLDS["beta"]
    ]
    assert {item.role for item in rows} == {ExampleRole.TRAIN}
    assert not any(item.ruleset_heldout for item in rows)


def test_an_extra_example_has_a_channel_of_its_own_and_the_weight_of_one() -> None:
    built = build_with(extra())
    (row, *_) = (item for item in built.data.examples if item.pair_id == "beta|synthetic-one")
    assert row.attributes.channel_id == "synthetic"
    assert row.attributes.platform == "reddit"
    assert (row.verdict, row.severity, row.rule_ids) == (Verdict.V2, 2, ("beta-01",))
    assert (row.message.text, row.message.parent) == ("<synthetic message>", "<synthetic parent>")
    assert row.inclusion_probability == 1.0
    pool_channels = {
        item.attributes.channel_id
        for item in built.data.examples
        if "synthetic" not in item.pair_id
    }
    assert "synthetic" not in pool_channels


def test_an_extra_example_is_never_a_test_row_and_the_pool_rows_are_unchanged() -> None:
    plain = make_builder().build(build_inputs())
    built = build_with(extra("one"), extra("two", "gamma"))
    synthetic = [item for item in built.data.examples if "synthetic" in item.pair_id]
    assert len(synthetic) == 4
    assert all(item.role is ExampleRole.TRAIN for item in synthetic)
    pool = tuple(item for item in built.data.examples if "synthetic" not in item.pair_id)
    assert pool == plain.data.examples


def test_the_report_counts_the_extra_examples_apart() -> None:
    built = build_with(extra())
    report = built.report
    assert report.synthetic_examples == 1
    assert report.rows == ROWS + 2
    assert report.rows_by_source["synthetic"] == 2
    assert report.rows_by_label_origin[LabelOrigin.SYNTHETIC.value] == 2
    assert report.rows_by_verdict["V2"] == 2
    assert report.verdicts_by_fold_and_role["1/train"]["V2"] == 1
    assert report.pairs == 18


def test_an_extra_example_of_an_unknown_ruleset_stops_the_build() -> None:
    with pytest.raises(TrainingDataBuildError, match="ruleset"):
        build_with(extra(ruleset_id="nowhere", rule_ids=("nowhere-01",)))


def test_an_extra_example_of_a_ruleset_that_no_pair_holds_out_stops_the_build() -> None:
    delta = make_ruleset("delta", [("delta-01", "<delta rule>")])
    inputs = build_inputs()
    with pytest.raises(TrainingDataBuildError, match="held out"):
        build_with(
            extra(ruleset_id="delta", rule_ids=("delta-01",)), rulesets=(*inputs.rulesets, delta)
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"verdict": Verdict.V0, "severity": 0},
        {"verdict": Verdict.V1, "severity": 3},
        {"rule_ids": ("alpha-01",)},
        {"rule_ids": ("beta-01", "beta-01")},
    ],
)
def test_an_extra_example_off_the_valid_grid_or_citing_a_wrong_rule_stops_the_build(
    changes: dict[str, object],
) -> None:
    with pytest.raises(TrainingDataBuildError):
        build_with(extra(**changes))


def test_two_extra_examples_with_one_id_for_one_ruleset_stop_the_build() -> None:
    with pytest.raises(TrainingDataBuildError, match="repeated"):
        build_with(extra("one"), extra("one", message=MessageText(text="<other>")))


def test_the_example_id_is_a_short_slug() -> None:
    with pytest.raises(ValueError, match="example_id"):
        extra("Not A Slug")


def test_no_fold_trains_on_a_synthetic_row_of_a_ruleset_it_holds_out() -> None:
    extras = [extra(f"e-{ruleset}", ruleset) for ruleset in RULESET_FOLDS]
    built = build_with(*extras)
    synthetic = [item for item in built.data.examples if item.attributes.channel_id == "synthetic"]
    assert len(synthetic) == len(RULESET_FOLDS) * (len(RULESET_FOLDS) - 1)
    for fold in built.data.folds:
        rows = built.data.fold(fold)
        held_out = {item.ruleset_id for item in rows.test if item.ruleset_heldout}
        assert held_out
        assert not held_out & {item.ruleset_id for item in rows.train}
    assert all(RULESET_FOLDS[item.ruleset_id] != item.fold for item in synthetic)


def build_guarded(guard: FlagByText, *extras: ExtraExample) -> TrainingDataBuild:
    return make_builder(guard=guard).build(dataclasses.replace(build_inputs(), extras=extras))


def test_an_extra_example_the_minors_guard_flags_has_no_row_and_is_counted() -> None:
    flagged_message = extra("one", message=MessageText(text="<flagged message>"))
    flagged_parent = extra("two", message=MessageText(text="<fine>", parent="<flagged parent>"))
    built = build_guarded(
        FlagByText("<flagged message>", "<flagged parent>"),
        flagged_message,
        flagged_parent,
        extra("three"),
    )
    ids = {item.pair_id for item in built.data.examples if "synthetic" in item.pair_id}
    assert ids == {"beta|synthetic-three"}
    assert (built.report.synthetic_examples, built.report.synthetic_minor_excluded) == (1, 2)
    assert built.report.rows_by_source["synthetic"] == 2


def test_extra_examples_the_guard_does_not_flag_are_all_kept_and_none_is_counted_as_excluded() -> (
    None
):
    built = build_with(extra("one"), extra("two", "gamma"))
    assert (built.report.synthetic_examples, built.report.synthetic_minor_excluded) == (2, 0)


def test_a_build_whose_every_extra_example_is_flagged_adds_no_row() -> None:
    plain = make_builder().build(build_inputs())
    built = build_guarded(FlagByText("<synthetic message>"), extra())
    assert built.data.examples == plain.data.examples
    assert (built.report.synthetic_examples, built.report.synthetic_minor_excluded) == (0, 1)
