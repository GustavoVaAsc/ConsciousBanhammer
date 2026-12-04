import json

import polars as pl
import pytest

from banhammer.labeling import POSITION_BIN_COUNT, Stage1InputError, measure_position_bias

ORDERS = {
    "alpha": ("a1", "a2", "a3", "a4", "a5"),
    "beta": ("b1", "b2"),
    "solo": ("s1",),
}


def labels(rows: list[tuple[str, str | None, list[str]]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "ruleset_id": [ruleset for ruleset, _, _ in rows],
            "verdict": [verdict for _, verdict, _ in rows],
            "rule_ids": [rule_ids for _, _, rule_ids in rows],
        },
        schema={
            "ruleset_id": pl.String,
            "verdict": pl.String,
            "rule_ids": pl.List(pl.String),
        },
    )


def test_the_first_rule_is_position_zero_and_the_last_is_position_one() -> None:
    bias = measure_position_bias(
        labels([("alpha", "V1", ["a1"]), ("alpha", "V1", ["a5"]), ("beta", "V2", ["b2"])]), ORDERS
    )
    assert bias.overall.cited == 3
    assert bias.overall.mean == pytest.approx(2 / 3)
    assert bias.overall.observed[0] == pytest.approx(1 / 3)
    assert bias.overall.observed[-1] == pytest.approx(2 / 3)
    assert sum(bias.overall.observed) == pytest.approx(1.0)


def test_only_the_first_cited_rule_counts_as_the_primary() -> None:
    bias = measure_position_bias(labels([("alpha", "V1", ["a2", "a5", "a1"])]), ORDERS)
    assert bias.overall.mean == pytest.approx(0.25)


def test_the_uniform_expectation_is_the_share_of_each_bin_in_the_ruleset_of_each_pair() -> None:
    bias = measure_position_bias(labels([("alpha", "V1", ["a1"])]), ORDERS)
    assert bias.by_ruleset["alpha"].expected == pytest.approx((0.2,) * POSITION_BIN_COUNT)
    two_rules = measure_position_bias(labels([("beta", "V1", ["b1"])]), ORDERS)
    assert two_rules.by_ruleset["beta"].expected == pytest.approx((0.5, 0, 0, 0, 0.5))


def test_the_overall_expectation_mixes_the_rulesets_by_their_cited_pairs() -> None:
    bias = measure_position_bias(
        labels([("alpha", "V1", ["a1"]), ("beta", "V1", ["b1"]), ("beta", "V1", ["b2"])]), ORDERS
    )
    expected = (0.2 / 3 + 2 * 0.5 / 3, 0.2 / 3, 0.2 / 3, 0.2 / 3, 0.2 / 3 + 2 * 0.5 / 3)
    assert bias.overall.expected == pytest.approx(expected)


def test_a_judge_that_always_cites_the_first_rule_shows_in_every_group() -> None:
    rows = [("alpha", "V1" if n % 2 else "V2", ["a1"]) for n in range(10)]
    bias = measure_position_bias(labels(rows), ORDERS)
    assert bias.overall.mean == 0.0
    assert bias.overall.observed[0] == 1.0
    assert set(bias.by_verdict) == {"V1", "V2"}
    assert bias.by_verdict["V1"].cited == bias.by_verdict["V2"].cited == 5
    assert bias.by_verdict["V2"].observed[0] == 1.0
    assert set(bias.by_ruleset) == {"alpha"}


def test_a_pass_cites_no_rule_and_an_unanswered_pair_is_left_out() -> None:
    bias = measure_position_bias(
        labels([("alpha", "V0", []), ("alpha", None, []), ("alpha", "V1", ["a3"])]), ORDERS
    )
    assert bias.overall.cited == 1
    assert bias.overall.mean == 0.5
    assert set(bias.by_verdict) == {"V1"}


def test_a_ruleset_with_a_single_rule_has_no_position_and_is_left_out() -> None:
    bias = measure_position_bias(labels([("solo", "V1", ["s1"]), ("beta", "V1", ["b1"])]), ORDERS)
    assert bias.overall.cited == 1
    assert set(bias.by_ruleset) == {"beta"}


def test_no_cited_pair_gives_an_empty_histogram_and_no_groups() -> None:
    bias = measure_position_bias(labels([("alpha", "V0", [])]), ORDERS)
    assert bias.overall.cited == 0
    assert bias.overall.mean is None
    assert bias.overall.observed == (0.0,) * POSITION_BIN_COUNT
    assert bias.by_verdict == {}
    assert bias.by_ruleset == {}


def test_a_primary_rule_that_is_not_in_the_ruleset_stops_with_a_count_and_no_id() -> None:
    with pytest.raises(Stage1InputError, match="1 cited primary") as raised:
        measure_position_bias(labels([("alpha", "V1", ["secret-rule-id"])]), ORDERS)
    assert "secret-rule-id" not in str(raised.value)


def test_the_metric_is_json_with_counts_and_shares_only() -> None:
    bias = measure_position_bias(labels([("alpha", "V1", ["a2"])]), ORDERS)
    document = json.loads(bias.model_dump_json())
    assert set(document) == {"overall", "by_verdict", "by_ruleset"}
    assert set(document["overall"]) == {"cited", "mean", "observed", "expected"}
    assert "a2" not in bias.model_dump_json()
