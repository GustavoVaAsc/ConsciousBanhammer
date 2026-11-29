"""The invariants on the shape of the split: held-out counts, folds, balance and the quota.

The plan (`n_folds`, `holdout`, `messages_per_ruleset`) comes from `params.yaml`, so the checks
hold the artifacts to what was asked for, not to what the manifest says was done.

A stratum (language and platform) may differ by at most `MAX_STRATUM_SPREAD` rulesets between
folds. That is a fixed fact, not a tunable: dealing n rulesets over k folds evenly leaves counts
that differ by at most one, so a larger spread is a fault of the dealing, never a tolerance.
"""

from collections.abc import Iterable
from statistics import fmean

import polars as pl

from banhammer.core.constants import Language
from banhammer.pairing.constants import (
    FOLD_PREFIX,
    MAX_STRATUM_SPREAD,
    TEST_PARTITION,
    Column,
)
from banhammer.pairing.invariant_artifacts import PairingArtifacts
from banhammer.pairing.settings import InvariantSettings
from banhammer.pairing.violation_lines import found

SIZE = "len"


class FoldShape:
    """Checks that the partitions of the rulesets and the pairs have the planned shape."""

    def __init__(self, artifacts: PairingArtifacts, settings: InvariantSettings) -> None:
        """Hold `artifacts` to the plan and the tolerances in `settings`."""
        self._artifacts = artifacts
        self._settings = settings
        self._fold_names = tuple(
            f"{FOLD_PREFIX}{number}" for number in range(1, settings.n_folds + 1)
        )

    def held_out_counts(self) -> tuple[str, ...]:
        """The number of held-out rulesets of each language is the configured one."""
        held_out = self._artifacts.ruleset_partitions.filter(
            pl.col(Column.PARTITION) == TEST_PARTITION
        )
        return found(
            *(
                _unequal(
                    f"held-out {language.value} rulesets",
                    held_out.filter(pl.col(Column.LANGUAGE) == language.value).height,
                    self._settings.holdout.count(language),
                )
                for language in Language
            ),
        )

    def fold_count(self) -> tuple[str, ...]:
        """The folds are exactly `fold_1` to `fold_<n_folds>` and each holds a ruleset."""
        names = set(self._folds()[Column.PARTITION])
        if names != set(self._fold_names):
            return (f"the rulesets are in folds {sorted(names)}, not {list(self._fold_names)}",)
        return ()

    def balanced(self) -> tuple[str, ...]:
        """Each stratum is spread evenly over the folds and no fold's size is off the mean."""
        return found(*self._stratum_spread(), *self._fold_sizes())

    def language_share(self) -> tuple[str, ...]:
        """The Spanish share of the held-out rulesets is that of the training rulesets."""
        partitions = self._artifacts.ruleset_partitions
        held_out = partitions.filter(pl.col(Column.PARTITION) == TEST_PARTITION)
        training = partitions.filter(pl.col(Column.PARTITION) != TEST_PARTITION)
        if held_out.is_empty():
            return ("the test partition holds no ruleset",)
        gap = abs(_share(held_out, Language.ES) - _share(training, Language.ES))
        if gap > self._settings.holdout_share_tolerance:
            return (
                f"the Spanish share of the held-out rulesets differs from the training share "
                f"by {gap:.3f}, above {self._settings.holdout_share_tolerance}",
            )
        return ()

    def quota_reported(self) -> tuple[str, ...]:
        """Each ruleset has the quota of pairs or one per duplicate group available to it.

        A ruleset with fewer pairs is in the manifest's shortfall, with the missing count, and
        none has more than the quota.
        """
        quota = self._settings.messages_per_ruleset
        sizes = self._pairs_per_ruleset()
        available = self._groups_available()
        expected = {name: quota - size for name, size in sizes.items() if size < quota}
        above = sorted(name for name, size in sizes.items() if size > quota)
        unjustified = sorted(
            name for name, size in sizes.items() if size < min(quota, available[name])
        )
        reported = self._artifacts.manifest.counts.pair_shortfall
        lines = []
        if expected != reported:
            lines.append(
                f"the manifest reports a shortfall of {dict(sorted(reported.items()))}, "
                f"the pairs give {dict(sorted(expected.items()))}"
            )
        if above:
            lines.append(f"ruleset(s) {', '.join(above)} have more than {quota} pairs")
        if unjustified:
            lines.append(
                f"ruleset(s) {', '.join(unjustified)} have fewer pairs than the duplicate groups "
                "of their partition and language allow"
            )
        return tuple(lines)

    def _groups_available(self) -> dict[str, int]:
        groups = (
            self._artifacts.assigned_source_messages()
            .group_by(Column.LANGUAGE, Column.PARTITION)
            .agg(pl.col(Column.DUP_GROUP_ID).n_unique().alias(SIZE))
        )
        count = {(language, partition): size for language, partition, size in groups.iter_rows()}
        rulesets = self._artifacts.ruleset_partitions
        return {
            ruleset: count.get((language, partition), 0)
            for ruleset, language, partition in rulesets.select(
                Column.RULESET_ID, Column.LANGUAGE, Column.PARTITION
            ).iter_rows()
        }

    def _pairs_per_ruleset(self) -> dict[str, int]:
        counts = self._artifacts.pairs.group_by(Column.RULESET_ID).len()
        sizes = dict.fromkeys(self._artifacts.ruleset_partitions[Column.RULESET_ID], 0)
        return sizes | dict(zip(counts[Column.RULESET_ID], counts[SIZE], strict=True))

    def _folds(self) -> pl.DataFrame:
        return self._artifacts.ruleset_partitions.filter(pl.col(Column.PARTITION) != TEST_PARTITION)

    def _stratum_spread(self) -> Iterable[str | None]:
        per_fold = self._folds().group_by(Column.LANGUAGE, Column.PLATFORM, Column.PARTITION).len()
        for (language, platform), group in per_fold.group_by(Column.LANGUAGE, Column.PLATFORM):
            counts = dict.fromkeys(self._fold_names, 0) | dict(
                zip(group[Column.PARTITION], group[SIZE], strict=True)
            )
            if max(counts.values()) - min(counts.values()) > MAX_STRATUM_SPREAD:
                yield (
                    f"the {language}/{platform} rulesets are unevenly spread over the folds: "
                    f"{dict(sorted(counts.items()))}"
                )

    def _fold_sizes(self) -> Iterable[str | None]:
        counts = self._artifacts.pairs.group_by(Column.PARTITION).len()
        paired = dict(zip(counts[Column.PARTITION], counts[SIZE], strict=True))
        sizes = {name: paired.get(name, 0) for name in self._fold_names}
        mean = fmean(sizes.values())
        tolerance = self._settings.fold_size_tolerance
        off = sorted(name for name, size in sizes.items() if abs(size - mean) > tolerance * mean)
        if off:
            yield (
                f"fold(s) {', '.join(off)} hold pairs further than {tolerance} "
                f"of the mean fold size {mean:.1f}: {dict(sorted(sizes.items()))}"
            )


def _unequal(what: str, actual: int, expected: int) -> str | None:
    return None if actual == expected else f"{actual} {what}, {expected} configured"


def _share(rulesets: pl.DataFrame, language: Language) -> float:
    if rulesets.is_empty():
        return 0.0
    return rulesets.filter(pl.col(Column.LANGUAGE) == language).height / rulesets.height
