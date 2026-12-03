import numpy as np

from banhammer.evaluation import ClusterBootstrap, EvaluationSettings, Metric, MetricSuite
from banhammer.evaluation.constants import FLAT_SYSTEM, LLAMA_GUARD_SYSTEM, MODEL_SYSTEM
from evaluation_power import design, study


def test_the_held_out_pairs_have_the_planned_rulesets_channels_and_systems() -> None:
    systems = study().held_out(
        design(heldout_rulesets=3, pairs_per_ruleset=25, pairs_per_channel=10),
        np.random.default_rng(0),
    )
    assert set(systems) == {MODEL_SYSTEM, FLAT_SYSTEM, LLAMA_GUARD_SYSTEM}
    data = systems[MODEL_SYSTEM]
    assert data.size == 75
    assert data.n_rulesets == 3
    assert np.unique(data.channel_codes).size == 9
    assert not data.inputs.contrast_member.any()


def test_the_systems_share_the_pairs_so_they_can_be_compared() -> None:
    systems = study().held_out(design(), np.random.default_rng(0))
    reference = systems[MODEL_SYSTEM]
    assert all(data.aligned_with(reference) for data in systems.values())


def test_the_true_accuracy_of_each_system_is_the_one_of_the_effects() -> None:
    big = design(heldout_rulesets=400, pairs_per_ruleset=20)
    systems = study().held_out(big, np.random.default_rng(0))
    accuracy = {
        name: float((data.inputs.true_verdict == data.inputs.pred_verdict).mean())
        for name, data in systems.items()
    }
    assert abs(accuracy[MODEL_SYSTEM] - 0.65) < 0.02
    assert abs(accuracy[FLAT_SYSTEM] - 0.60) < 0.02
    assert abs(accuracy[LLAMA_GUARD_SYSTEM] - 0.60) < 0.02


def test_the_seen_pairs_hold_the_model_only() -> None:
    systems = study().seen(design(seen_rulesets=4, pairs_per_ruleset=20), np.random.default_rng(0))
    assert set(systems) == {MODEL_SYSTEM}
    assert systems[MODEL_SYSTEM].n_rulesets == 4


def test_a_contrast_pair_is_two_rows_of_one_unit_in_one_channel() -> None:
    small = design(contrast_pairs=30, pairs_per_channel=10)
    systems = study().contrast(small, np.random.default_rng(0))
    data = systems[MODEL_SYSTEM]
    assert data.size == 60
    assert data.inputs.contrast_member.all()
    assert np.unique(data.unit_codes).size == 30
    assert np.array_equal(data.channel_codes[::2], data.channel_codes[1::2])
    assert np.unique(data.channel_codes).size == 3


def test_the_flat_baseline_solves_no_contrast_pair_and_the_others_some() -> None:
    systems = study().contrast(design(contrast_pairs=200), np.random.default_rng(0))
    solved = {name: float(data.inputs.contrast_solved.mean()) for name, data in systems.items()}
    assert solved[FLAT_SYSTEM] == 0.0
    assert 0.2 < solved[MODEL_SYSTEM] < 0.6
    assert 0.0 < solved[LLAMA_GUARD_SYSTEM] < solved[MODEL_SYSTEM]


def test_the_bootstrap_reads_the_contrast_accuracy_of_the_synthetic_pairs() -> None:
    systems = study().contrast(design(contrast_pairs=100), np.random.default_rng(0))
    settings = EvaluationSettings(
        n_resamples=20,
        confidence_level=0.9,
        min_slice_size=1,
        calibration_bins=10,
        min_rulesets=1,
        channel_level=True,
    )
    result = ClusterBootstrap(settings, MetricSuite(10)).run(systems, np.random.default_rng(0))
    estimates = {
        model.model: next(
            item for item in model.metrics if item.metric is Metric.CONTRAST_PAIR_ACCURACY
        ).estimate
        for model in result.models
    }
    assert estimates[FLAT_SYSTEM] == 0.0
    assert estimates[MODEL_SYSTEM] == systems[MODEL_SYSTEM].inputs.contrast_solved.mean()
