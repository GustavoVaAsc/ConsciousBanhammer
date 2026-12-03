"""Assignment of rulesets to the `test` partition and to the grouped folds (D11, steps 2 and 3).

Held-out rulesets are drawn per language, spread over the platforms, and a held-out ruleset that
has no canonical cluster absent from every training ruleset is swapped for a training ruleset of
the same language (proposal 4.2). When `pairing.holdout_pinned` names rulesets they are the
held-out ones, and none is swapped: a pinned ruleset without a new cluster is reported instead.
The training rulesets are then dealt into folds so that each language and platform stratum is
spread as evenly as the ruleset count allows.
"""

from collections import Counter
from collections.abc import Sequence
from itertools import chain, islice, zip_longest

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict

from banhammer.core.constants import Language
from banhammer.pairing.constants import FOLD_PREFIX, TEST_PARTITION, Column
from banhammer.pairing.errors import PartitionError
from banhammer.pairing.settings import PairingBuildSettings


def partition_names(n_folds: int) -> tuple[str, ...]:
    """The partition names in order: `test`, then `fold_1` up to `fold_<n_folds>`."""
    return (TEST_PARTITION, *(f"{FOLD_PREFIX}{index}" for index in range(1, n_folds + 1)))


class RulesetInfo(BaseModel):
    """What the partitioner needs to know of a ruleset: its stratum, size and canonical clusters."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ruleset_id: str
    language: str
    platform: str
    rule_count: int
    cluster_ids: frozenset[str]

    @property
    def stratum(self) -> tuple[str, str]:
        """The language and platform the ruleset is stratified by."""
        return (self.language, self.platform)

    @classmethod
    def collect(cls, rulesets: pl.DataFrame, clusters: pl.DataFrame) -> tuple["RulesetInfo", ...]:
        """Join the rulesets frame with the cluster ids of each ruleset, ordered by ruleset id."""
        cluster_ids = {
            ruleset_id: frozenset(members)
            for ruleset_id, members in clusters.group_by(Column.RULESET_ID)
            .agg(pl.col(Column.CLUSTER_ID))
            .iter_rows()
        }
        return tuple(
            cls(
                ruleset_id=row[Column.RULESET_ID],
                language=row[Column.LANGUAGE],
                platform=row[Column.PLATFORM],
                rule_count=row[Column.RULE_COUNT],
                cluster_ids=cluster_ids.get(row[Column.RULESET_ID], frozenset()),
            )
            for row in rulesets.sort(Column.RULESET_ID).iter_rows(named=True)
        )


class RulesetAssignment(BaseModel):
    """The partition of every ruleset, and how the new-cluster repair ended.

    `without_new_cluster` lists the held-out rulesets that still have no cluster absent from
    training after `swaps` swaps; the split invariant suite fails on a non-empty list.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    partitions: dict[str, str]
    swaps: int
    without_new_cluster: tuple[str, ...]


class RulesetPartitioner:
    """Chooses the held-out rulesets, repairs them, and deals the rest into folds."""

    def __init__(self, settings: PairingBuildSettings, rng: np.random.Generator) -> None:
        """Use `settings` for the counts and `rng` for the draw of the held-out rulesets."""
        self._settings = settings
        self._rng = rng

    def assign(self, rulesets: Sequence[RulesetInfo]) -> RulesetAssignment:
        """Assign every ruleset to `test` or to one of the folds.

        Raises:
            PartitionError: A language has no ruleset left for training after the hold-out, the
                training rulesets are fewer than the folds, or the pinned rulesets are not
                ruleset ids of the corpus or do not match the held-out count of each language.
        """
        ordered = sorted(rulesets, key=lambda ruleset: ruleset.ruleset_id)
        test = self._draw_holdout(ordered)
        training = [ruleset for ruleset in ordered if ruleset not in test]
        self._require_a_ruleset_per_fold(training)
        test, training, swaps = self._repair(test, training)
        partitions = {ruleset.ruleset_id: TEST_PARTITION for ruleset in test}
        partitions |= self._deal_folds(training)
        return RulesetAssignment(
            partitions=partitions,
            swaps=swaps,
            without_new_cluster=tuple(
                sorted(ruleset.ruleset_id for ruleset in _without_new_cluster(test, training))
            ),
        )

    def _draw_holdout(self, rulesets: Sequence[RulesetInfo]) -> list[RulesetInfo]:
        self._require_pinned_rulesets_exist(rulesets)
        held_out: list[RulesetInfo] = []
        for language in Language:
            candidates = [ruleset for ruleset in rulesets if ruleset.language == language]
            count = self._settings.holdout.count(language)
            if count and count >= len(candidates):
                message = (
                    f"cannot hold out {count} of {len(candidates)} {language.value} rulesets: "
                    "training needs at least one"
                )
                raise PartitionError(message)
            held_out += self._choose(candidates, language, count)
        return held_out

    def _require_pinned_rulesets_exist(self, rulesets: Sequence[RulesetInfo]) -> None:
        unknown = sorted(
            set(self._settings.holdout_pinned) - {ruleset.ruleset_id for ruleset in rulesets}
        )
        if unknown:
            message = f"pairing.holdout_pinned names rulesets that are not in the corpus: {unknown}"
            raise PartitionError(message)

    def _choose(
        self, candidates: Sequence[RulesetInfo], language: Language, count: int
    ) -> list[RulesetInfo]:
        if not self._settings.holdout_pinned:
            return self._spread_over_platforms(candidates, count)
        pinned = [
            ruleset for ruleset in candidates if ruleset.ruleset_id in self._settings.holdout_pinned
        ]
        if len(pinned) != count:
            message = (
                f"{len(pinned)} pinned {language.value} ruleset(s), but pairing.holdout "
                f"asks for {count}"
            )
            raise PartitionError(message)
        return pinned

    def _spread_over_platforms(
        self, candidates: Sequence[RulesetInfo], count: int
    ) -> list[RulesetInfo]:
        platforms = sorted({ruleset.platform for ruleset in candidates})
        queues = [
            self._shuffled([ruleset for ruleset in candidates if ruleset.platform == platform])
            for platform in self._shuffled(platforms)
        ]
        interleaved = chain.from_iterable(zip_longest(*queues))
        return list(islice((ruleset for ruleset in interleaved if ruleset is not None), count))

    def _shuffled[ItemT](self, items: Sequence[ItemT]) -> list[ItemT]:
        order = self._rng.permutation(len(items))
        return [items[index] for index in order]

    def _require_a_ruleset_per_fold(self, training: Sequence[RulesetInfo]) -> None:
        if len(training) < self._settings.n_folds:
            message = (
                f"{len(training)} training ruleset(s) cannot fill {self._settings.n_folds} folds"
            )
            raise PartitionError(message)

    def _repair(
        self, test: list[RulesetInfo], training: list[RulesetInfo]
    ) -> tuple[list[RulesetInfo], list[RulesetInfo], int]:
        if self._settings.holdout_pinned:
            return test, training, 0
        tried: set[frozenset[str]] = set()
        swaps = 0
        for _ in range(self._settings.repair_max_tries):
            failing = _without_new_cluster(test, training)
            if not failing:
                break
            partner = _best_partner(failing[0], test, training, tried)
            if partner is None:
                break
            tried.add(frozenset({failing[0].ruleset_id, partner.ruleset_id}))
            test, training = _swapped(test, training, failing[0], partner)
            swaps += 1
        return test, training, swaps

    def _deal_folds(self, training: Sequence[RulesetInfo]) -> dict[str, str]:
        names = partition_names(self._settings.n_folds)[1:]
        in_stratum: list[Counter[tuple[str, str]]] = [Counter() for _ in names]
        rules_in_fold = [0] * len(names)
        partitions: dict[str, str] = {}
        for ruleset in sorted(training, key=lambda item: (-item.rule_count, item.ruleset_id)):
            fold = min(
                range(len(names)),
                key=lambda index: (in_stratum[index][ruleset.stratum], rules_in_fold[index], index),
            )
            in_stratum[fold][ruleset.stratum] += 1
            rules_in_fold[fold] += ruleset.rule_count
            partitions[ruleset.ruleset_id] = names[fold]
        return partitions


def _without_new_cluster(
    test: Sequence[RulesetInfo], training: Sequence[RulesetInfo]
) -> list[RulesetInfo]:
    seen = frozenset().union(*(ruleset.cluster_ids for ruleset in training))
    return [ruleset for ruleset in test if not ruleset.cluster_ids - seen]


def _swapped(
    test: Sequence[RulesetInfo],
    training: Sequence[RulesetInfo],
    held_out: RulesetInfo,
    partner: RulesetInfo,
) -> tuple[list[RulesetInfo], list[RulesetInfo]]:
    return (
        [partner if ruleset == held_out else ruleset for ruleset in test],
        [held_out if ruleset == partner else ruleset for ruleset in training],
    )


def _best_partner(
    held_out: RulesetInfo,
    test: Sequence[RulesetInfo],
    training: Sequence[RulesetInfo],
    tried: set[frozenset[str]],
) -> RulesetInfo | None:
    """The training ruleset of the same language that is the best to swap with `held_out`.

    The best leaves the fewest held-out rulesets without a new cluster after the swap, then is of
    the same platform, then brings the most clusters that no training ruleset has.
    """

    def cost(partner: RulesetInfo) -> tuple[int, bool, int, str]:
        new_test, new_training = _swapped(test, training, held_out, partner)
        seen = frozenset().union(*(ruleset.cluster_ids for ruleset in new_training))
        return (
            len(_without_new_cluster(new_test, new_training)),
            partner.platform != held_out.platform,
            -len(partner.cluster_ids - seen),
            partner.ruleset_id,
        )

    candidates = [
        candidate
        for candidate in training
        if candidate.language == held_out.language
        and frozenset({held_out.ruleset_id, candidate.ruleset_id}) not in tried
    ]
    return min(candidates, key=cost, default=None)
