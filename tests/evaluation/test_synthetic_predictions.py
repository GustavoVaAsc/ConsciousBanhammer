import numpy as np
import polars as pl
import pytest

from banhammer.core.constants import PAIR_ID_SEPARATOR
from banhammer.evaluation import (
    Column,
    SamplingColumn,
    Split,
    SyntheticEvaluation,
    SyntheticPredictions,
    attach_sampling,
    parse_frame,
    pool_folds,
)
from evaluation_synthetic import synthetic_settings

SETTINGS = synthetic_settings()


def generate(seed: int = 0) -> SyntheticEvaluation:
    return SyntheticPredictions(SETTINGS, np.random.default_rng(seed)).generate()


def test_every_model_has_a_frame_per_fold_with_every_column() -> None:
    data = generate()
    assert set(data.predictions) == {model.name for model in SETTINGS.models}
    for folds in data.predictions.values():
        assert sorted(folds) == list(range(1, SETTINGS.n_folds + 1))
        for frame in folds.values():
            assert set(frame.columns) == set(Column)


def test_a_pair_is_in_the_test_set_of_one_fold_and_the_models_share_the_pairs_and_the_gold() -> (
    None
):
    data = generate()
    pooled = {name: pool_folds(folds) for name, folds in data.predictions.items()}
    first, *others = pooled.values()
    assert first[Column.PAIR_ID].n_unique() == first.height
    for other in others:
        for column in (Column.PAIR_ID, Column.GOLD_VERDICT, Column.GOLD_RULE, Column.RULESET_ID):
            assert other[column].to_list() == first[column].to_list()
        assert other[Column.PRED_VERDICT].to_list() != first[Column.PRED_VERDICT].to_list()


def test_a_ruleset_is_held_out_in_its_own_fold_only() -> None:
    data = generate()
    folds = dict(data.ruleset_partitions.select("ruleset_id", "fold").iter_rows())
    assert sorted(set(folds.values())) == list(range(1, SETTINGS.n_folds + 1))
    for fold, frame in next(iter(data.predictions.values())).items():
        held_out = frame.filter(pl.col(Column.SPLIT) == Split.HELD_OUT)
        assert held_out.height > 0
        assert {folds[ruleset] for ruleset in held_out[Column.RULESET_ID]} == {fold}
        seen = frame.filter(pl.col(Column.SPLIT) == Split.SEEN)
        assert fold not in {folds[ruleset] for ruleset in seen[Column.RULESET_ID]}


def test_each_pooled_frame_parses_with_its_sampling_table() -> None:
    data = generate()
    for folds in data.predictions.values():
        frame = attach_sampling(pool_folds(folds), data.sampling)
        parsed = parse_frame(frame)
        assert parsed.size == frame.height
        assert parsed.inputs.probability_scored.all()
        assert parsed.inputs.contrast_member.any()
        assert (parsed.inputs.weights > 1.0).any()


def test_the_sampling_table_has_a_row_per_pair_and_the_probability_of_its_source() -> None:
    data = generate()
    probabilities = {source.name: source.inclusion_probability for source in SETTINGS.sources}
    pair_ids = pool_folds(next(iter(data.predictions.values())))[Column.PAIR_ID]
    assert sorted(data.sampling[SamplingColumn.PAIR_ID]) == sorted(pair_ids)
    for source, probability in data.sampling.select(
        SamplingColumn.SOURCE, SamplingColumn.INCLUSION_PROBABILITY
    ).iter_rows():
        assert probabilities[source] == probability


def test_the_clusters_list_every_rule_once_and_hold_new_and_shared_clusters() -> None:
    data = generate()
    clusters = data.rule_clusters
    assert clusters["rule_id"].n_unique() == clusters.height
    assert clusters.height == SETTINGS.n_rulesets * SETTINGS.rules_per_ruleset
    sizes = clusters.group_by("cluster_id").len()["len"].unique().to_list()
    assert sorted(sizes) == [1, SETTINGS.n_rulesets]


def test_pair_ids_name_their_ruleset() -> None:
    frame = pool_folds(next(iter(generate().predictions.values())))
    for pair_id, ruleset in frame.select(Column.PAIR_ID, Column.RULESET_ID).iter_rows():
        assert pair_id.startswith(ruleset + PAIR_ID_SEPARATOR)


def test_the_same_seed_gives_the_same_data_and_another_seed_another() -> None:
    first, second, other = generate(seed=1), generate(seed=1), generate(seed=2)
    name = SETTINGS.models[0].name
    assert first.predictions[name][1].equals(second.predictions[name][1])
    assert not first.predictions[name][1].equals(other.predictions[name][1])


def test_a_more_accurate_model_is_right_more_often() -> None:
    data = generate()
    accuracy = {
        name: float(
            (
                pool_folds(folds)[Column.GOLD_VERDICT] == pool_folds(folds)[Column.PRED_VERDICT]
            ).mean()
        )
        for name, folds in data.predictions.items()
    }
    ranked = sorted(SETTINGS.models, key=lambda model: model.accuracy)
    assert [accuracy[model.name] for model in ranked] == sorted(accuracy.values())


def test_the_synthetic_settings_are_checked() -> None:
    with pytest.raises(ValueError, match="sum to 1"):
        synthetic_settings(sources=[{**SOURCE, "share": 0.5}])
    with pytest.raises(ValueError, match="distribution"):
        synthetic_settings(sources=[{**SOURCE, "verdict_probabilities": [0.5, 0.5, 0.5, 0.5]}])


SOURCE = {
    "name": "only",
    "share": 1.0,
    "inclusion_probability": 0.5,
    "verdict_probabilities": [0.25, 0.25, 0.25, 0.25],
}
