import numpy as np
import polars as pl
import pytest

from banhammer.evaluation import (
    ClusterBootstrap,
    Column,
    EmptyEvaluationError,
    EvaluationData,
    FoldPoolingError,
    Metric,
    MetricSuite,
    ModelPair,
    SliceEvaluator,
    parse_frame,
    pool_folds,
)
from evaluation_frames import SETTINGS, prediction_frame

FOLDS = 5
RULESETS_PER_FOLD = 2
PAIRS = 3


def fold_frame(fold: int, *, flip_every: int = 0) -> pl.DataFrame:
    """The test set of `fold`: every ruleset is paired, the two held out in the fold are flagged."""
    rows = [
        {
            Column.PAIR_ID: f"r{ruleset}|f{fold}-{index}",
            Column.RULESET_ID: f"r{ruleset}",
            Column.CHANNEL_ID: f"ch{fold}-{index}",
            Column.SPLIT: "held_out" if (ruleset - 1) // RULESETS_PER_FOLD + 1 == fold else "seen",
            Column.GOLD_VERDICT: "V1",
            Column.PRED_VERDICT: "V2" if flip_every and index % flip_every == 0 else "V1",
        }
        for ruleset in range(1, FOLDS * RULESETS_PER_FOLD + 1)
        for index in range(PAIRS)
    ]
    return prediction_frame(rows)


def per_fold(**options: int) -> dict[int, pl.DataFrame]:
    return {fold: fold_frame(fold, **options) for fold in range(1, FOLDS + 1)}


def test_the_pooled_frame_holds_the_test_pairs_of_every_fold_once() -> None:
    pooled = pool_folds(per_fold())
    assert pooled.height == FOLDS * FOLDS * RULESETS_PER_FOLD * PAIRS
    assert pooled["pair_id"].n_unique() == pooled.height
    assert sorted(pooled["fold"].unique().to_list()) == [1, 2, 3, 4, 5]
    assert pooled.filter(pl.col("fold") == 3).height == FOLDS * RULESETS_PER_FOLD * PAIRS


def test_the_pooled_frame_is_ordered_by_pair_id_whatever_the_order_of_the_folds() -> None:
    frames = per_fold()
    forward = pool_folds(frames)
    backward = pool_folds(dict(reversed(frames.items())))
    assert forward.equals(backward)
    assert forward["pair_id"].to_list() == sorted(forward["pair_id"].to_list())


def test_every_ruleset_counts_as_held_out_in_the_pool_though_each_is_held_out_in_one_fold() -> None:
    pooled = pool_folds(per_fold())
    held_out = pooled.filter(pl.col("split") == "held_out")
    assert held_out["ruleset_id"].n_unique() == FOLDS * RULESETS_PER_FOLD
    assert fold_frame(1).filter(pl.col("split") == "held_out")["ruleset_id"].n_unique() == 2


def test_the_pooled_frame_is_one_evaluation_with_all_rulesets_in_the_held_out_slice() -> None:
    pooled = pool_folds(per_fold())
    suite = MetricSuite(SETTINGS.calibration_bins)
    report = SliceEvaluator(SETTINGS, ClusterBootstrap(SETTINGS, suite)).evaluate(
        {"model": parse_frame(pooled)}, np.random.default_rng(0)
    )
    split = {(item.column, item.value): item for item in report.slices}
    assert split[(Column.SPLIT, "held_out")].n_rulesets == FOLDS * RULESETS_PER_FOLD
    assert split[(None, None)].n_pairs == pooled.height


def test_models_pooled_on_the_same_folds_are_aligned_and_share_their_bootstrap_draws() -> None:
    frames = {"model": pool_folds(per_fold()), "baseline": pool_folds(per_fold(flip_every=2))}
    data: dict[str, EvaluationData] = {name: parse_frame(frame) for name, frame in frames.items()}
    assert data["model"].aligned_with(data["baseline"])
    suite = MetricSuite(SETTINGS.calibration_bins)
    result = ClusterBootstrap(SETTINGS, suite).run(
        data, np.random.default_rng(0), [ModelPair(first="model", second="baseline")]
    )
    difference = result.differences[0]
    accuracy = next(item for item in difference.metrics if item.metric is Metric.ACCURACY)
    assert accuracy.estimate is not None
    assert accuracy.estimate > 0
    assert result.n_rulesets == FOLDS * RULESETS_PER_FOLD


def test_a_pair_in_the_test_set_of_two_folds_is_an_error() -> None:
    frames = per_fold()
    frames[2] = frames[1]
    with pytest.raises(FoldPoolingError, match="more than one fold"):
        pool_folds(frames)


def test_frames_with_different_columns_cannot_be_pooled() -> None:
    frames = per_fold()
    frames[2] = frames[2].drop(Column.DIALECT)
    with pytest.raises(FoldPoolingError, match="columns"):
        pool_folds(frames)


def test_a_frame_that_already_carries_a_fold_column_is_an_error() -> None:
    frames = per_fold()
    frames[1] = frames[1].with_columns(fold=pl.lit(1))
    with pytest.raises(FoldPoolingError, match="fold"):
        pool_folds(frames)


def test_no_folds_is_an_error() -> None:
    with pytest.raises(EmptyEvaluationError):
        pool_folds({})
