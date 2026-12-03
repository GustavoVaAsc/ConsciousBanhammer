"""The nested draw of the cluster bootstrap: clusters level by level, then units (D22)."""

from collections.abc import Sequence

import numpy as np

from banhammer.evaluation.errors import AmbiguousUnitError
from banhammer.evaluation.metrics import IntArray


class _Children:
    """The children of each node of one level, sorted by parent, with their start and count."""

    def __init__(self, parents: IntArray, n_parents: int) -> None:
        self.order = np.argsort(parents, kind="stable")
        self.count = np.bincount(parents, minlength=n_parents)
        self.start = np.cumsum(self.count) - self.count

    def pick(self, nodes: IntArray, rng: np.random.Generator) -> IntArray:
        """For each node, as many children as it has, drawn uniformly with replacement."""
        owners = np.repeat(nodes, self.count[nodes])
        picked = rng.integers(0, self.count[owners])
        return self.order[self.start[owners] + picked]


class ClusterLayout:
    """Index tables of a set of pairs that make one bootstrap draw a few array operations.

    The clusters are nested levels, outermost first (rulesets, then channels within each). A
    draw takes as many clusters of the first level as there are, with replacement, then within
    each drawn cluster as many clusters of the next level as it holds, with replacement, and so
    on down to the units, so each stage keeps the size of its cluster. A unit is one pair, or
    all the pairs of a contrast pair, which a draw never splits. A unit must lie in one cluster
    of every level: a unit that does not has no owner, and the layout refuses it.
    """

    def __init__(self, cluster_levels: Sequence[IntArray], unit_codes: IntArray) -> None:
        """Index the pairs by unit and the units by cluster.

        Args:
            cluster_levels: The cluster code of each pair at each level, outermost first. A
                code at a level need not be unique across the clusters of the level above: a
                cluster is the code together with the cluster it lies in.
            unit_codes: The unit of each pair.

        Raises:
            AmbiguousUnitError: The pairs of one unit lie in two clusters of some level.
        """
        units, unit_of_pair = np.unique(unit_codes, return_inverse=True)
        unit_of_pair = unit_of_pair.reshape(-1)
        self._unit_pairs = np.bincount(unit_of_pair, minlength=units.size)
        self._unit_start = np.cumsum(self._unit_pairs) - self._unit_pairs
        self._pair_order = np.argsort(unit_of_pair, kind="stable")
        self._children: list[_Children] = []
        parent_of_unit = np.zeros(units.size, dtype=np.intp)
        n_parents = 1
        for codes in cluster_levels:
            owner = self._single_owner(codes, unit_of_pair, units.size)
            nodes, node_of_unit = np.unique(
                np.column_stack([parent_of_unit, owner]), axis=0, return_inverse=True
            )
            self._children.append(_Children(nodes[:, 0], n_parents))
            parent_of_unit, n_parents = node_of_unit.reshape(-1), nodes.shape[0]
        self._children.append(_Children(parent_of_unit, n_parents))

    def draw(self, rng: np.random.Generator) -> IntArray:
        """The indices of the pairs of one resample, in drawn order and with repeats."""
        nodes = np.zeros(1, dtype=np.intp)
        for children in self._children:
            nodes = children.pick(nodes, rng)
        sizes = self._unit_pairs[nodes]
        first = np.repeat(self._unit_start[nodes], sizes)
        offset = np.arange(sizes.sum()) - np.repeat(np.cumsum(sizes) - sizes, sizes)
        return self._pair_order[first + offset]

    @staticmethod
    def _single_owner(codes: IntArray, unit_of_pair: IntArray, n_units: int) -> IntArray:
        owner = np.empty(n_units, dtype=np.intp)
        owner[unit_of_pair] = codes
        if (owner[unit_of_pair] != codes).any():
            message = "a unit has pairs in two clusters of one level"
            raise AmbiguousUnitError(message)
        return owner
