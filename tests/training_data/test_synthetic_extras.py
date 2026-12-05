from pathlib import Path

import pytest

from banhammer.core.constants import Language, Verdict
from banhammer.labeling import SyntheticExampleError, SyntheticStore
from banhammer.models import ExampleRole, MessageText
from banhammer.training_data import ExtraExample, TrainingDataSources, extras_of
from synthetic_double import example
from training_data_scenario import RULESET_FOLDS, make_builder
from training_data_workspace import write_workspace


def test_a_kept_example_becomes_an_extra_example_with_the_label_it_was_written_for() -> None:
    (extra,) = extras_of(
        [
            example(
                "b01-001",
                ruleset="beta",
                rule_id="beta-02",
                verdict=Verdict.V3,
                severity=1,
                language=Language.EN,
                message="<message>",
                parent="<parent>",
            )
        ]
    )
    assert extra == ExtraExample(
        example_id="b01-001",
        ruleset_id="beta",
        language=Language.EN,
        message=MessageText(text="<message>", parent="<parent>"),
        verdict=Verdict.V3,
        severity=1,
        rule_ids=("beta-02",),
    )


def test_an_example_without_a_parent_has_a_message_without_one_and_the_order_is_kept() -> None:
    extras = extras_of([example("b01-002"), example("b01-001", parent="<parent>")])
    assert [item.example_id for item in extras] == ["b01-002", "b01-001"]
    assert [item.message.parent for item in extras] == [None, "<parent>"]


def test_no_kept_example_gives_no_extra_example() -> None:
    assert extras_of([]) == ()


def test_the_sources_read_the_kept_examples_as_extra_examples(tmp_path: Path) -> None:
    kept = [example("b01-001", ruleset="beta", parent="<parent>"), example("b01-002")]
    inputs = TrainingDataSources(write_workspace(tmp_path, kept=kept)).read()
    assert inputs.extras == extras_of(kept)


def test_a_missing_file_of_kept_examples_stops_the_read(tmp_path: Path) -> None:
    where = write_workspace(tmp_path)
    (where.synthetic_dir / "synthetic_kept.jsonl").unlink()
    with pytest.raises(SyntheticExampleError, match="does not exist"):
        TrainingDataSources(where).read()


def test_an_empty_file_of_kept_examples_gives_no_extras(tmp_path: Path) -> None:
    where = write_workspace(tmp_path)
    assert SyntheticStore(where.synthetic_dir).read_kept() == ()
    assert TrainingDataSources(where).read().extras == ()


def test_the_build_counts_the_kept_examples_and_gives_each_its_parent_in_every_other_fold(
    tmp_path: Path,
) -> None:
    kept = [
        example("b01-001", ruleset="beta", parent="<parent>"),
        example("b01-002", ruleset="alpha", verdict=Verdict.V3, severity=3),
    ]
    inputs = TrainingDataSources(write_workspace(tmp_path, kept=kept)).read()
    built = make_builder().build(inputs)
    assert built.report.synthetic_examples == 2
    assert built.report.rows_by_source["synthetic"] == 2 * (len(RULESET_FOLDS) - 1)
    rows = [item for item in built.data.examples if "synthetic" in item.pair_id]
    assert {item.role for item in rows} == {ExampleRole.TRAIN}
    with_parent = [item for item in rows if item.pair_id == "beta|synthetic-b01-001"]
    assert [item.message.parent for item in with_parent] == ["<parent>"] * 2
    assert {item.fold for item in with_parent} == {
        fold for ruleset, fold in RULESET_FOLDS.items() if ruleset != "beta"
    }
    without = [item for item in rows if item.pair_id == "alpha|synthetic-b01-002"]
    assert {item.message.parent for item in without} == {None}
    assert {(item.verdict, item.severity) for item in without} == {(Verdict.V3, 3)}
