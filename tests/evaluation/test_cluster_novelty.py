import logging

import numpy as np
import polars as pl
import pytest

from banhammer.evaluation import (
    ClusterBootstrap,
    Column,
    InvalidFrameError,
    MetricSuite,
    NoveltyLabeller,
    SliceEvaluator,
    parse_frame,
    pool_folds,
)
from evaluation_frames import SETTINGS, prediction_frame

RULE_CLUSTERS = pl.DataFrame(
    {
        "ruleset_id": ["A", "A", "B", "B", "C", "C", "D", "E"],
        "rule_id": ["A.1", "A.2", "B.1", "B.2", "C.1", "C.2", "D.1", "E.1"],
        "cluster_id": ["c1", "c2", "c1", "c3", "c3", "c4", "c9", "c9"],
    }
)
RULESET_FOLDS = pl.DataFrame(
    {"ruleset_id": ["A", "B", "C", "D", "E"], "fold": [1, 2, 3, 4, 4]},
    schema={"ruleset_id": pl.String, "fold": pl.Int64},
)
SCHEMA = {
    "pair_id": pl.String,
    "ruleset_id": pl.String,
    "gold_rule": pl.String,
    "split": pl.String,
    "fold": pl.Int64,
}


def labelled(rows: list[dict[str, object]], clusters: pl.DataFrame = RULE_CLUSTERS) -> pl.DataFrame:
    frame = pl.DataFrame([{"split": "held_out"} | row for row in rows], schema=SCHEMA)
    return NoveltyLabeller(clusters, RULESET_FOLDS).label(frame)


def novelty(rows: list[dict[str, object]]) -> list[str | None]:
    return labelled(rows)["cluster_novelty"].to_list()


def test_a_cluster_that_another_fold_holds_out_is_in_the_training_clusters_of_the_fold() -> None:
    rows = [
        {"pair_id": "p1", "ruleset_id": "A", "gold_rule": "A.1", "fold": 1},
        {"pair_id": "p2", "ruleset_id": "B", "gold_rule": "B.2", "fold": 2},
        {"pair_id": "p3", "ruleset_id": "C", "gold_rule": "C.1", "fold": 3},
    ]
    assert novelty(rows) == ["seen_cluster"] * 3


def test_a_cluster_of_no_other_fold_is_new() -> None:
    rows = [
        {"pair_id": "p1", "ruleset_id": "A", "gold_rule": "A.2", "fold": 1},
        {"pair_id": "p2", "ruleset_id": "C", "gold_rule": "C.2", "fold": 3},
    ]
    assert novelty(rows) == ["new_cluster", "new_cluster"]


def test_a_cluster_shared_only_by_rulesets_held_out_together_is_new_to_their_fold() -> None:
    rows = [
        {"pair_id": "p1", "ruleset_id": "D", "gold_rule": "D.1", "fold": 4},
        {"pair_id": "p2", "ruleset_id": "E", "gold_rule": "E.1", "fold": 4},
    ]
    assert novelty(rows) == ["new_cluster", "new_cluster"]


def test_a_cluster_held_out_in_two_folds_is_seen_by_each_of_them() -> None:
    clusters = RULE_CLUSTERS.with_columns(
        cluster_id=pl.when(pl.col("rule_id") == "B.2").then(pl.lit("c4")).otherwise("cluster_id")
    )
    rows = [
        {"pair_id": "p1", "ruleset_id": "B", "gold_rule": "B.2", "fold": 2},
        {"pair_id": "p2", "ruleset_id": "C", "gold_rule": "C.2", "fold": 3},
    ]
    assert labelled(rows, clusters)["cluster_novelty"].to_list() == ["seen_cluster"] * 2


def test_a_seen_pair_and_a_pair_without_a_gold_rule_have_no_novelty() -> None:
    rows = [
        {"pair_id": "p1", "ruleset_id": "A", "gold_rule": "A.2", "fold": 2, "split": "seen"},
        {"pair_id": "p2", "ruleset_id": "A", "gold_rule": None, "fold": 1},
    ]
    assert novelty(rows) == [None, None]


def test_the_rows_are_kept_in_order_and_the_novelty_column_is_added() -> None:
    rows = [
        {"pair_id": "p2", "ruleset_id": "A", "gold_rule": "A.2", "fold": 1},
        {"pair_id": "p1", "ruleset_id": "B", "gold_rule": "B.1", "fold": 2},
    ]
    result = labelled(rows)
    assert result["pair_id"].to_list() == ["p2", "p1"]
    assert result.columns == [*SCHEMA, "cluster_novelty"]


def test_a_gold_rule_the_clusters_do_not_know_is_an_error() -> None:
    rows = [{"pair_id": "p1", "ruleset_id": "A", "gold_rule": "A.9", "fold": 1}]
    with pytest.raises(InvalidFrameError, match="gold rule"):
        labelled(rows)


def test_a_held_out_pair_in_a_fold_that_does_not_hold_its_ruleset_out_is_an_error() -> None:
    rows = [{"pair_id": "p1", "ruleset_id": "A", "gold_rule": "A.2", "fold": 2}]
    with pytest.raises(InvalidFrameError, match="held out"):
        labelled(rows)


def test_a_ruleset_without_a_fold_is_an_error() -> None:
    rows = [{"pair_id": "p1", "ruleset_id": "Z", "gold_rule": "Z.1", "fold": 1}]
    with pytest.raises(InvalidFrameError, match="ruleset"):
        labelled(rows)


def test_a_rule_listed_twice_in_the_clusters_is_an_error() -> None:
    doubled = pl.concat([RULE_CLUSTERS, RULE_CLUSTERS.head(1)])
    with pytest.raises(InvalidFrameError, match="more than once"):
        NoveltyLabeller(doubled, RULESET_FOLDS)


def test_ruleset_folds_without_a_fold_column_are_an_error() -> None:
    with pytest.raises(InvalidFrameError, match="fold"):
        NoveltyLabeller(RULE_CLUSTERS, RULESET_FOLDS.drop("fold"))


def test_the_new_cluster_pairs_are_counted_per_fold_and_a_fold_without_any_is_warned_about(
    caplog: pytest.LogCaptureFixture,
) -> None:
    rows = [
        {"pair_id": "p1", "ruleset_id": "A", "gold_rule": "A.2", "fold": 1},
        {"pair_id": "p2", "ruleset_id": "B", "gold_rule": "B.1", "fold": 2},
        {"pair_id": "p3", "ruleset_id": "C", "gold_rule": "C.2", "fold": 3},
    ]
    labeller = NoveltyLabeller(RULE_CLUSTERS, RULESET_FOLDS)
    labelled_rows = labeller.label(
        pl.DataFrame([{"split": "held_out"} | r for r in rows], schema=SCHEMA)
    )
    with caplog.at_level(logging.WARNING):
        counts = labeller.new_cluster_counts(labelled_rows)
    assert counts == {1: 1, 2: 0, 3: 1}
    assert "fold(s) [2]" in caplog.text


def pooled_predictions() -> pl.DataFrame:
    """Test sets of three folds: each ruleset is held out in its own fold and seen in the others."""
    held_out_in = {"A": 1, "B": 2, "C": 3}
    gold = {"A": "A.2", "B": "B.1", "C": "C.2"}
    per_fold = {
        fold: prediction_frame(
            [
                {
                    Column.PAIR_ID: f"{ruleset}-{fold}-{index}",
                    Column.RULESET_ID: ruleset,
                    Column.CHANNEL_ID: f"ch{fold}-{index}",
                    Column.SPLIT: "held_out" if held_out_in[ruleset] == fold else "seen",
                    Column.GOLD_RULE: gold[ruleset],
                    Column.GOLD_VERDICT: "V1",
                    Column.PRED_VERDICT: "V1" if index else "V2",
                }
                for ruleset in held_out_in
                for index in range(2)
            ]
        )
        for fold in (1, 2, 3)
    }
    return pool_folds(per_fold)


def test_the_slice_of_new_clusters_is_computed_per_fold_on_the_pooled_predictions() -> None:
    pooled = NoveltyLabeller(RULE_CLUSTERS, RULESET_FOLDS).label(pooled_predictions())
    suite = MetricSuite(SETTINGS.calibration_bins)
    report = SliceEvaluator(SETTINGS, ClusterBootstrap(SETTINGS, suite)).evaluate(
        {"model": parse_frame(pooled)}, np.random.default_rng(0)
    )
    sizes = {(item.column, item.value): (item.n_pairs, item.n_rulesets) for item in report.slices}
    assert sizes[(Column.CLUSTER_NOVELTY, "new_cluster")] == (4, 2)
    assert sizes[(Column.CLUSTER_NOVELTY, "seen_cluster")] == (2, 1)
    assert sizes[(Column.SPLIT, "held_out")] == (6, 3)
