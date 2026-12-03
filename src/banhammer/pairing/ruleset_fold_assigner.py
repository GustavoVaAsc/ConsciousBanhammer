"""Assignment of every ruleset to the outer fold in which it is held out (D42).

The rulesets are dealt one by one into `pairing.outer_folds` folds, stratified by language and
platform: a ruleset goes to the fold that holds the fewest rulesets of its stratum, then the
fewest of its language, then the fewest rulesets, then the first of a seeded fold order. The
strata are dealt largest first, and the rulesets of a stratum in a seeded order. So the rulesets of
a stratum differ by at most one between folds, a stratum with fewer rulesets than folds never puts
two in a fold while another fold has none, and the single-ruleset strata land where their
language and the fold sizes need them.
"""

from collections import Counter
from collections.abc import Sequence
from itertools import groupby

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict

from banhammer.core.constants import Language
from banhammer.pairing.constants import Column
from banhammer.pairing.errors import PartitionError
from banhammer.pairing.settings import PairingBuildSettings


class RulesetInfo(BaseModel):
    """What the assigner needs to know of a ruleset: its id and its language and platform."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ruleset_id: str
    language: str
    platform: str

    @property
    def stratum(self) -> tuple[str, str]:
        """The language and platform the ruleset is stratified by."""
        return (self.language, self.platform)

    @classmethod
    def collect(cls, rulesets: pl.DataFrame) -> tuple["RulesetInfo", ...]:
        """The rulesets of the S1 rulesets frame, ordered by ruleset id."""
        return tuple(
            cls(
                ruleset_id=row[Column.RULESET_ID],
                language=row[Column.LANGUAGE],
                platform=row[Column.PLATFORM],
            )
            for row in rulesets.sort(Column.RULESET_ID).iter_rows(named=True)
        )


class RulesetFoldAssigner:
    """Deals the rulesets into the outer folds, one fold for each ruleset to be held out in."""

    def __init__(self, settings: PairingBuildSettings, rng: np.random.Generator) -> None:
        """Deal into `settings.outer_folds` folds, drawing the seeded orders from `rng`."""
        self._n_folds = settings.outer_folds
        self._rng = rng

    def assign(self, rulesets: Sequence[RulesetInfo]) -> dict[str, int]:
        """The fold, from 1, in which each ruleset is held out.

        Raises:
            PartitionError: A language has fewer rulesets than folds, so a fold would hold none.
        """
        ordered = sorted(rulesets, key=lambda ruleset: ruleset.ruleset_id)
        self._require_a_ruleset_of_each_language_per_fold(ordered)
        tie_rank = {fold: rank for rank, fold in enumerate(self._shuffled(self._folds()))}
        in_stratum: Counter[tuple[int, tuple[str, str]]] = Counter()
        in_language: Counter[tuple[int, str]] = Counter()
        in_fold: Counter[int] = Counter()
        folds: dict[str, int] = {}
        for ruleset in self._dealing_order(ordered):
            fold = min(
                self._folds(),
                key=lambda candidate: (
                    in_stratum[candidate, ruleset.stratum],
                    in_language[candidate, ruleset.language],
                    in_fold[candidate],
                    tie_rank[candidate],
                ),
            )
            in_stratum[fold, ruleset.stratum] += 1
            in_language[fold, ruleset.language] += 1
            in_fold[fold] += 1
            folds[ruleset.ruleset_id] = fold
        return folds

    def _folds(self) -> list[int]:
        return list(range(1, self._n_folds + 1))

    def _shuffled[ItemT](self, items: Sequence[ItemT]) -> list[ItemT]:
        return [items[index] for index in self._rng.permutation(len(items))]

    def _dealing_order(self, ordered: Sequence[RulesetInfo]) -> list[RulesetInfo]:
        strata = [
            list(members)
            for _, members in groupby(
                sorted(ordered, key=lambda ruleset: ruleset.stratum),
                key=lambda ruleset: ruleset.stratum,
            )
        ]
        strata.sort(key=len, reverse=True)
        return [ruleset for members in strata for ruleset in self._shuffled(members)]

    def _require_a_ruleset_of_each_language_per_fold(self, rulesets: Sequence[RulesetInfo]) -> None:
        counts = Counter(ruleset.language for ruleset in rulesets)
        short = [
            f"{language.value} ({counts[language]})"
            for language in Language
            if counts[language] < self._n_folds
        ]
        if short:
            message = (
                f"every fold must hold a ruleset of each language, but {self._n_folds} folds "
                f"cannot be filled with: {', '.join(short)}"
            )
            raise PartitionError(message)
