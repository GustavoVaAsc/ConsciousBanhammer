import dataclasses

import polars as pl
import pytest

from banhammer.core.constants import Language, Verdict
from banhammer.models import ExampleRole, TrainingExample
from banhammer.training_data import (
    BuildInputs,
    LabelOrigin,
    LeftOutReason,
    TrainingDataBuild,
    TrainingDataBuildError,
    TrainingDataSettings,
)
from training_data_scenario import (
    RULESET_FOLDS,
    build_inputs,
    default_labels,
    failed_lead_label,
    human_label,
    make_builder,
    message_id,
    pair_id,
)

HIT = pair_id("alpha", 1, 1)
SECOND_HIT = pair_id("beta", 2, 1)
PAIRS = 18
ROWS = 42


def build(inputs: BuildInputs | None = None) -> TrainingDataBuild:
    return make_builder().build(build_inputs() if inputs is None else inputs)


def rows_of(built: TrainingDataBuild, pair: str) -> list[TrainingExample]:
    return [item for item in built.data.examples if item.pair_id == pair]


def only(built: TrainingDataBuild, pair: str, fold: int) -> TrainingExample:
    (match,) = (item for item in rows_of(built, pair) if item.fold == fold)
    return match


def message_of(item: TrainingExample) -> str:
    return item.pair_id.split("|")[1]


def test_every_pair_row_becomes_one_example_in_its_fold_with_its_role() -> None:
    built = build()
    assert len(built.data.examples) == ROWS
    assert built.data.folds == (1, 2, 3)
    assert {(item.pair_id, item.fold) for item in built.data.examples} == {
        (row["pair_id"], row["fold"]) for row in build_inputs().pairs.iter_rows(named=True)
    }
    assert sum(item.role is ExampleRole.TEST for item in built.data.examples) == PAIRS


def test_a_pair_is_a_test_row_once_and_the_held_out_flag_marks_its_ruleset_fold() -> None:
    built = build()
    test_rows = [item for item in built.data.examples if item.role is ExampleRole.TEST]
    assert len({item.pair_id for item in test_rows}) == PAIRS
    for item in test_rows:
        assert item.ruleset_heldout == (RULESET_FOLDS[item.ruleset_id] == item.fold)


def test_the_label_of_the_lead_model_is_the_label_of_every_row_of_the_pair() -> None:
    built = build()
    assert {(item.verdict, item.severity, item.rule_ids) for item in rows_of(built, HIT)} == {
        (Verdict.V1, 1, ("alpha-01",))
    }
    passed = rows_of(built, pair_id("alpha", 1, 0))
    assert {(item.verdict, item.severity, item.rule_ids) for item in passed} == {
        (Verdict.V0, 0, ())
    }


def test_a_row_carries_the_message_parent_channel_language_platform_and_rule_type() -> None:
    built = build()
    row = only(built, HIT, 2)
    assert (row.message.text, row.message.parent) == (
        f"<text of {message_id(1, 1)}>",
        "<parent of the hit message>",
    )
    assert (row.attributes.channel_id, row.attributes.language) == ("channel-1", Language.EN)
    assert (row.attributes.platform, row.attributes.rule_type) == ("reddit", "conduct")
    assert only(built, pair_id("gamma", 3, 1), 1).attributes.platform == "discord"
    passed = only(built, pair_id("alpha", 1, 0), 2)
    assert (passed.message.parent, passed.attributes.rule_type) == (None, None)


def test_the_inclusion_probability_is_the_one_of_the_sampling_design() -> None:
    built = build()
    assert only(built, pair_id("alpha", 1, 1), 2).inclusion_probability == 0.25
    mined = only(built, pair_id("alpha", 3, 1), 2)
    assert (mined.inclusion_probability, mined.weight) == (0.5, 2.0)


def test_the_rulesets_keep_the_order_of_their_rules() -> None:
    built = build()
    by_id = {ruleset.ruleset_id: ruleset for ruleset in built.data.rulesets}
    assert set(by_id) == set(RULESET_FOLDS)
    assert by_id["beta"].rule_ids == ("beta-01", "beta-02", "beta-03")
    assert by_id["beta"].rules[1].item.text == "<beta rule 2>"


def test_no_test_message_and_no_held_out_ruleset_is_in_the_training_rows_of_its_fold() -> None:
    built = build()
    for fold in built.data.folds:
        data = built.data.fold(fold)
        test_messages = {message_of(item) for item in data.test}
        test_channels = {item.attributes.channel_id for item in data.test}
        assert not test_messages & {message_of(item) for item in data.train}
        assert not test_channels & {item.attributes.channel_id for item in data.train}
        held_out = {item.ruleset_id for item in data.test if item.ruleset_heldout}
        assert held_out == {ruleset for ruleset, at in RULESET_FOLDS.items() if at == fold}
        assert not held_out & {item.ruleset_id for item in data.train}


def test_the_owners_label_overrides_the_lead_in_every_row_of_the_pair() -> None:
    owner = human_label(HIT, Verdict.V2, 3, ("alpha-02",))
    built = build(build_inputs(human={HIT: owner}))
    assert {(item.verdict, item.severity, item.rule_ids) for item in rows_of(built, HIT)} == {
        (Verdict.V2, 3, ("alpha-02",))
    }
    assert built.report.rows_by_label_origin == {
        LabelOrigin.HUMAN.value: len(rows_of(built, HIT)),
        LabelOrigin.LEAD.value: ROWS - len(rows_of(built, HIT)),
    }
    assert (built.report.human_labelled_pairs, built.report.human_disagreements) == (1, 1)


def test_an_owner_label_that_cites_a_rule_outside_the_ruleset_stops_the_build() -> None:
    owner = human_label(HIT, Verdict.V1, 1, ("beta-01",))
    with pytest.raises(TrainingDataBuildError, match="rule"):
        build(build_inputs(human={HIT: owner}))


def test_a_pair_the_lead_failed_has_no_rows_and_is_counted_not_treated_as_v0() -> None:
    labels = default_labels() | {HIT: failed_lead_label(HIT, ("alpha-01",))}
    built = build(build_inputs(labels=labels))
    assert rows_of(built, HIT) == []
    left = built.report.left_out[LeftOutReason.LEAD_FAILED.value]
    assert (left.pairs, left.rows) == (1, 3)
    assert len(built.data.examples) == ROWS - 3
    assert built.report.pairs == PAIRS


def test_a_pair_with_no_step_b_row_stops_the_build_as_a_partial_labelling_run() -> None:
    labels = {pair: label for pair, label in default_labels().items() if pair != SECOND_HIT}
    with pytest.raises(TrainingDataBuildError, match="partial labelling run"):
        build(build_inputs(labels=labels))


def test_a_pair_with_no_step_b_row_but_an_owner_label_is_kept() -> None:
    labels = {pair: label for pair, label in default_labels().items() if pair != SECOND_HIT}
    owner = human_label(SECOND_HIT, Verdict.V0, 0)
    built = build(build_inputs(labels=labels, human={SECOND_HIT: owner}))
    assert {item.verdict for item in rows_of(built, SECOND_HIT)} == {Verdict.V0}


def test_the_owner_labels_a_pair_the_lead_failed_and_it_is_kept() -> None:
    labels = default_labels() | {HIT: failed_lead_label(HIT, ("alpha-01",))}
    owner = human_label(HIT, Verdict.V0, 0)
    built = build(build_inputs(labels=labels, human={HIT: owner}))
    assert {item.verdict for item in rows_of(built, HIT)} == {Verdict.V0}
    assert LeftOutReason.LEAD_FAILED.value not in built.report.left_out


def test_a_build_with_no_labelled_pair_stops_with_a_clear_error() -> None:
    labels = {pair: failed_lead_label(pair, ("alpha-01",)) for pair in default_labels()}
    builder = make_builder(TrainingDataSettings(max_unlabelled_fraction=1.0))
    with pytest.raises(TrainingDataBuildError, match="no example"):
        builder.build(build_inputs(labels=labels))


def test_the_dev_message_has_no_training_row_but_keeps_its_test_rows() -> None:
    built = build(build_inputs(dev_pair_ids=frozenset({HIT})))
    dev_rows = [item for item in built.data.examples if message_of(item) == message_id(1, 1)]
    assert {item.role for item in dev_rows} == {ExampleRole.TEST}
    assert len(dev_rows) == len(RULESET_FOLDS)
    left = built.report.left_out[LeftOutReason.DEV_MESSAGE.value]
    assert (left.pairs, left.rows) == (3, 4)
    assert built.report.dev_pairs == 1
    assert len(built.data.examples) == ROWS - 4


def test_the_test_row_of_a_dev_pair_carries_the_owners_label() -> None:
    owner = human_label(HIT, Verdict.V0, 0)
    built = build(build_inputs(human={HIT: owner}, dev_pair_ids=frozenset({HIT})))
    (row,) = rows_of(built, HIT)
    assert (row.role, row.verdict) == (ExampleRole.TEST, Verdict.V0)


def test_a_dev_pair_that_is_not_a_pair_of_the_pool_stops_the_build() -> None:
    with pytest.raises(TrainingDataBuildError, match="dev"):
        build(build_inputs(dev_pair_ids=frozenset({"alpha|elsewhere"})))


@pytest.mark.parametrize("frame", ["sampling", "messages", "channels"])
def test_a_pair_without_its_sampling_text_or_channel_stops_the_build(frame: str) -> None:
    inputs = build_inputs()
    short = getattr(inputs, frame).head(2)
    with pytest.raises(TrainingDataBuildError, match=frame):
        build(dataclasses.replace(inputs, **{frame: short}))


def test_a_message_text_given_twice_stops_the_build_instead_of_doubling_its_rows() -> None:
    inputs = build_inputs()
    doubled = pl.concat([inputs.messages, inputs.messages.head(1)])
    with pytest.raises(TrainingDataBuildError, match="more than once"):
        build(dataclasses.replace(inputs, messages=doubled))


def test_a_channel_in_both_the_training_and_the_test_rows_of_a_fold_stops_the_build() -> None:
    inputs = build_inputs()
    leaky = inputs.channels.with_columns(
        pl.when(pl.col("message_id") == message_id(1, 1))
        .then(pl.lit("channel-2"))
        .otherwise(pl.col("channel_id"))
        .alias("channel_id")
    )
    with pytest.raises(TrainingDataBuildError, match="channel"):
        build(dataclasses.replace(inputs, channels=leaky))


def test_a_held_out_ruleset_in_a_training_row_of_its_fold_stops_the_build() -> None:
    inputs = build_inputs()
    leaked = pl.DataFrame(
        {
            "pair_id": [pair_id("alpha", 3, 1)],
            "ruleset_id": ["alpha"],
            "message_id": [message_id(3, 1)],
            "language": ["en"],
            "fold": [1],
            "role": ["train"],
            "ruleset_heldout": [False],
            "parent_message_id": [None],
            "parent_text": [None],
        },
        schema_overrides={"parent_message_id": pl.String, "parent_text": pl.String},
    )
    pairs = pl.concat([inputs.pairs, leaked.select(inputs.pairs.columns)])
    with pytest.raises(TrainingDataBuildError, match="held out"):
        build(dataclasses.replace(inputs, pairs=pairs))


def test_the_report_counts_rows_by_verdict_fold_role_source_and_origin() -> None:
    report = build().report
    assert (report.pairs, report.rows) == (PAIRS, ROWS)
    assert report.rows_by_verdict == {"V0": 21, "V1": 21}
    assert report.rows_by_role == {"test": 18, "train": 24}
    assert sum(report.rows_by_fold.values()) == ROWS
    assert report.rows_by_source == {"mined": 14, "random": 28}
    assert report.rows_by_label_origin == {"lead": ROWS}
    assert report.verdicts_by_fold_and_role["1/test"] == {"V0": 3, "V1": 3}
    assert sum(sum(cell.values()) for cell in report.verdicts_by_fold_and_role.values()) == ROWS
    assert report.left_out == {}
    assert (report.dev_pairs, report.synthetic_examples) == (0, 0)


def test_the_same_inputs_give_the_same_data() -> None:
    assert build().data == build().data


def test_a_training_row_that_replies_to_a_dev_message_is_left_out_and_counted_apart() -> None:
    parent_pair = pair_id("alpha", 1, 0)
    built = build(build_inputs(dev_pair_ids=frozenset({parent_pair})))
    parent = built.report.left_out[LeftOutReason.DEV_PARENT.value]
    own = built.report.left_out[LeftOutReason.DEV_MESSAGE.value]
    assert (own.pairs, own.rows) == (3, 4)
    assert (parent.pairs, parent.rows) == (3, 4)
    assert len(built.data.examples) == ROWS - 8
    replies = [item for item in built.data.examples if message_of(item) == message_id(1, 1)]
    assert {item.role for item in replies} == {ExampleRole.TEST}
