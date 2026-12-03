"""Correct and wrong outcomes of several systems on the same clustered pairs (doc 4.4)."""

from collections.abc import Mapping
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

from banhammer.evaluation.metrics import BoolArray, FloatArray, IntArray
from banhammer.evaluation.power_settings import ClusterCorrelation


@dataclass(frozen=True)
class PairClusters:
    """The cluster of each pair at each level: its ruleset (if it has one) and its channel.

    In a hold-out design channel codes are unique across rulesets, so a channel lies in one
    ruleset. In a cross-validation design a channel is shared by the rulesets of a fold, so one
    code occurs under several rulesets and its effect is shared by their pairs. A contrast pair
    spans two rulesets and has none.
    """

    ruleset_codes: IntArray | None
    channel_codes: IntArray

    @property
    def size(self) -> int:
        """The number of pairs."""
        return int(self.channel_codes.size)


class ClusteredOutcomes:
    """Draws whether each system is right on each pair from a hierarchical latent model.

    A system is right on a pair when its latent score is above 0. The score is the probit of the
    system's accuracy, plus an effect of the pair's ruleset, one of its channel and one of the
    pair, drawn independently with variances `icc_ruleset`, `icc_channel` and the rest of 1. The
    effect of a ruleset or channel on two systems is correlated by `cluster_agreement` and that of
    a pair by `pair_agreement`, so systems share the difficulty of the same ruleset, channel and
    pair to that degree. The marginal accuracy of a system is its accuracy.
    The intra-cluster correlation is the one of the latent score: a binary outcome is correlated
    less (about 0.6 times it at an accuracy near 0.65).
    """

    def __init__(self, correlation: ClusterCorrelation) -> None:
        """Take the cluster variances and the correlation between systems."""
        self._correlation = correlation

    def correct(
        self,
        accuracies: Mapping[str, float],
        clusters: PairClusters,
        rng: np.random.Generator,
    ) -> dict[str, BoolArray]:
        """Whether each system, given by its accuracy, is right on each pair."""
        scores = self.latent_scores(accuracies, clusters, rng)
        return dict(zip(accuracies, scores > 0, strict=True))

    def latent_scores(
        self,
        accuracies: Mapping[str, float],
        clusters: PairClusters,
        rng: np.random.Generator,
    ) -> FloatArray:
        """The latent score of each system (rows, in the order of `accuracies`) on each pair."""
        n_systems, n_pairs = len(accuracies), clusters.size
        means = np.array([NormalDist().inv_cdf(accuracy) for accuracy in accuracies.values()])
        scores: FloatArray = np.tile(means[:, None], (1, n_pairs))
        cluster_variance = 0.0
        for codes, variance in self._levels(clusters):
            scores += self._effects(
                codes, variance, self._correlation.cluster_agreement, rng, n_systems
            )
            cluster_variance += variance
        scores += self._effects(
            np.arange(n_pairs),
            1.0 - cluster_variance,
            self._correlation.pair_agreement,
            rng,
            n_systems,
        )
        return scores

    def _levels(self, clusters: PairClusters) -> list[tuple[IntArray, float]]:
        levels = [(clusters.channel_codes, self._correlation.icc_channel)]
        if clusters.ruleset_codes is not None:
            levels.append((clusters.ruleset_codes, self._correlation.icc_ruleset))
        return levels

    @staticmethod
    def _effects(
        codes: IntArray, variance: float, rho: float, rng: np.random.Generator, n_systems: int
    ) -> FloatArray:
        n_clusters = int(codes.max()) + 1
        shared = rng.standard_normal(n_clusters)
        own = rng.standard_normal((n_systems, n_clusters))
        effects: FloatArray = np.sqrt(variance) * (np.sqrt(rho) * shared + np.sqrt(1.0 - rho) * own)
        picked: FloatArray = effects[:, codes]
        return picked
