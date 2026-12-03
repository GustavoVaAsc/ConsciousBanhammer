import numpy as np
import pytest

from banhammer.evaluation import ClusterCorrelation, ClusteredOutcomes, PairClusters

N_RULESETS = 3000
PER_RULESET = 20


def correlation(
    icc_ruleset: float = 0.1,
    icc_channel: float = 0.0,
    cluster_agreement: float = 0.9,
    pair_agreement: float = 0.5,
) -> ClusterCorrelation:
    return ClusterCorrelation(
        icc_ruleset=icc_ruleset,
        icc_channel=icc_channel,
        cluster_agreement=cluster_agreement,
        pair_agreement=pair_agreement,
    )


def clusters() -> PairClusters:
    rulesets = np.repeat(np.arange(N_RULESETS), PER_RULESET)
    return PairClusters(rulesets, np.repeat(np.arange(N_RULESETS * 2), PER_RULESET // 2))


def draw(model: ClusteredOutcomes, accuracies: dict[str, float], seed: int = 0):
    return model.correct(accuracies, clusters(), np.random.default_rng(seed))


def ruleset_variance(correct: np.ndarray) -> float:
    return float(correct.reshape(N_RULESETS, PER_RULESET).mean(axis=1).var())


def test_each_system_is_right_with_its_own_accuracy() -> None:
    outcomes = draw(ClusteredOutcomes(correlation()), {"a": 0.65, "b": 0.4, "c": 0.9})
    assert {name: round(float(right.mean()), 2) for name, right in outcomes.items()} == {
        "a": 0.65,
        "b": 0.4,
        "c": 0.9,
    }


def test_the_same_seed_gives_the_same_outcomes_and_another_seed_others() -> None:
    model = ClusteredOutcomes(correlation())
    systems = {"a": 0.6, "b": 0.5}
    first = draw(model, systems)
    again = draw(model, systems)
    assert all(np.array_equal(first[name], again[name]) for name in systems)
    assert not np.array_equal(first["a"], draw(model, systems, seed=1)["a"])


def test_a_higher_ruleset_correlation_spreads_the_accuracy_of_the_rulesets() -> None:
    spread = [
        ruleset_variance(draw(ClusteredOutcomes(correlation(icc_ruleset=icc)), {"a": 0.65})["a"])
        for icc in (0.0, 0.1, 0.3)
    ]
    assert spread[0] < spread[1] < spread[2]


def test_without_a_ruleset_effect_the_rulesets_vary_only_by_chance() -> None:
    right = draw(ClusteredOutcomes(correlation(icc_ruleset=0.0)), {"a": 0.65})["a"]
    chance = 0.65 * 0.35 / PER_RULESET
    assert ruleset_variance(right) == pytest.approx(chance, rel=0.1)


def test_systems_agree_more_on_a_pair_when_their_pair_effects_are_more_correlated() -> None:
    def agreement(pair_agreement: float) -> float:
        model = ClusteredOutcomes(correlation(cluster_agreement=1.0, pair_agreement=pair_agreement))
        right = draw(model, {"a": 0.6, "b": 0.6})
        return float((right["a"] == right["b"]).mean())

    assert agreement(0.0) < agreement(0.5) < agreement(1.0) == 1.0


def test_a_pair_with_no_ruleset_is_clustered_by_its_channel_alone() -> None:
    model = ClusteredOutcomes(correlation(icc_ruleset=0.5, icc_channel=0.0))
    pairs = PairClusters(None, np.repeat(np.arange(N_RULESETS), PER_RULESET))
    right = model.correct({"a": 0.65}, pairs, np.random.default_rng(0))["a"]
    assert ruleset_variance(right) == pytest.approx(0.65 * 0.35 / PER_RULESET, rel=0.1)


N_CLUSTERS = 2000
CLUSTER_SIZE = 200
LATENT_SYSTEMS = {"a": 0.5, "b": 0.5}


def cluster_means(scores: np.ndarray) -> np.ndarray:
    return scores.reshape(2, N_CLUSTERS, CLUSTER_SIZE).mean(axis=2)


def realised_cluster_effects(
    icc: float, agreement: float, *, by_ruleset: bool
) -> tuple[float, float]:
    """The variance of the cluster effect and its correlation between two systems.

    The accuracy 0.5 makes the latent mean 0, so the score is the cluster effect plus the pair
    effect. The pair effects of the two systems are independent here (`pair_agreement` 0) and
    average out over `CLUSTER_SIZE` pairs, so the covariance of the two cluster means is the
    covariance of the cluster effects and the variance of a mean exceeds the effect's by the
    known `(1 - icc) / CLUSTER_SIZE`.
    """
    model = ClusteredOutcomes(
        correlation(
            icc_ruleset=icc if by_ruleset else 0.0,
            icc_channel=0.0 if by_ruleset else icc,
            cluster_agreement=agreement,
            pair_agreement=0.0,
        )
    )
    codes = np.repeat(np.arange(N_CLUSTERS), CLUSTER_SIZE)
    clusters = PairClusters(codes, codes) if by_ruleset else PairClusters(None, codes)
    scores = model.latent_scores(LATENT_SYSTEMS, clusters, np.random.default_rng(0))
    first, second = cluster_means(scores)
    variance = float(np.var(first)) - (1 - icc) / CLUSTER_SIZE
    covariance = float(np.cov(first, second)[0, 1])
    return variance, covariance / variance


@pytest.mark.parametrize("by_ruleset", [True, False])
@pytest.mark.parametrize(("icc", "agreement"), [(0.1, 0.9), (0.3, 0.5), (0.05, 1.0)])
def test_the_realised_cluster_variance_and_agreement_are_the_configured_ones(
    icc: float, agreement: float, *, by_ruleset: bool
) -> None:
    variance, realised_agreement = realised_cluster_effects(icc, agreement, by_ruleset=by_ruleset)
    assert variance == pytest.approx(icc, abs=0.1 * icc + 0.005)
    assert realised_agreement == pytest.approx(agreement, abs=0.06)


@pytest.mark.parametrize("pair_agreement", [0.0, 0.5, 0.9])
def test_the_realised_pair_agreement_is_the_configured_one(pair_agreement: float) -> None:
    model = ClusteredOutcomes(correlation(icc_ruleset=0.0, pair_agreement=pair_agreement))
    scores = model.latent_scores(LATENT_SYSTEMS, clusters(), np.random.default_rng(0))
    assert np.corrcoef(scores)[0, 1] == pytest.approx(pair_agreement, abs=0.02)
    assert scores.var(axis=1) == pytest.approx([1.0, 1.0], abs=0.02)
