"""The invariants on the shape of the outer folds: count, languages, balance and the quota (D42).

The plan (`outer_folds`, `messages_per_ruleset`) comes from `params.yaml`, so the checks hold the
artifacts to what was asked for, not to what the manifest says was done.

A stratum (language and platform) may differ by at most `MAX_STRATUM_SPREAD` rulesets between
folds. That is a fixed fact, not a tunable: dealing n rulesets over k folds evenly leaves counts
that differ by at most one, so a larger spread is a fault of the dealing, never a tolerance.
"""

from collections.abc import Iterable
from statistics import fmean

import polars as pl

from banhammer.core.constants import Language
from banhammer.pairing.constants import MAX_STRATUM_SPREAD, SIZE, Column
from banhammer.pairing.invariant_artifacts import PairingArtifacts
from banhammer.pairing.settings import InvariantSettings
from banhammer.pairing.violation_lines import describe, describe_by_fold, found


class FoldShape:
    """Checks that the folds of the rulesets and the pairs have the planned shape."""

    def __init__(self, artifacts: PairingArtifacts, settings: InvariantSettings) -> None:
        """Hold `artifacts` to the plan and the tolerances in `settings`."""
        self._artifacts = artifacts
        self._settings = settings
        self._folds = tuple(range(1, settings.outer_folds + 1))

    def fold_count(self) -> tuple[str, ...]:
        """The rulesets are held out in exactly the folds 1 to `outer_folds`."""
        held = set(self._artifacts.ruleset_partitions[Column.FOLD])
        if held != set(self._folds):
            return (f"the rulesets are held out in folds {sorted(held)}, not {list(self._folds)}",)
        return ()

    def both_languages(self) -> tuple[str, ...]:
        """Every fold holds out a ruleset of each language and has test pairs of each."""
        held = set(
            self._artifacts.ruleset_partitions.select(Column.LANGUAGE, Column.FOLD).iter_rows()
        )
        tested = set(self._artifacts.test_pairs().select(Column.LANGUAGE, Column.FOLD).iter_rows())
        return found(
            *(
                f"fold {fold} {what} {language.value}"
                for fold in self._folds
                for language in Language
                for what, present in (
                    ("holds out no ruleset of language", (language.value, fold) in held),
                    ("has no test pair of language", (language.value, fold) in tested),
                )
                if not present
            )
        )

    def rulesets_have_test_pairs(self) -> tuple[str, ...]:
        """Every ruleset has test pairs in every fold, the fold that holds it out and the others."""
        tested = set(
            self._artifacts.test_pairs().select(Column.RULESET_ID, Column.FOLD).iter_rows()
        )
        missing = pl.DataFrame(
            [
                (ruleset, fold)
                for ruleset in self._artifacts.ruleset_partitions[Column.RULESET_ID]
                for fold in self._folds
                if (ruleset, fold) not in tested
            ],
            schema={Column.RULESET_ID: pl.String, Column.FOLD: pl.Int64},
            orient="row",
        )
        return found(
            *describe_by_fold("ruleset(s) without a test pair", missing, Column.RULESET_ID)
        )

    def balanced(self) -> tuple[str, ...]:
        """Each stratum is spread evenly over the folds and no fold's test set is off the mean."""
        return found(*self._stratum_spread(), *self._fold_sizes())

    def language_share(self) -> tuple[str, ...]:
        """The Spanish share of the rulesets held out in a fold is that of all the rulesets."""
        rulesets = self._artifacts.ruleset_partitions
        overall = _share(rulesets, Language.ES)
        tolerance = self._settings.fold_language_share_tolerance
        gaps = {
            fold: abs(_share(rulesets.filter(pl.col(Column.FOLD) == fold), Language.ES) - overall)
            for fold in self._folds
            if rulesets.filter(pl.col(Column.FOLD) == fold).height
        }
        return tuple(
            f"fold {fold}: the Spanish share of the held-out rulesets differs from the share of "
            f"all rulesets by {gap:.3f}, above {tolerance}"
            for fold, gap in gaps.items()
            if gap > tolerance
        )

    def quota_met(self) -> tuple[str, ...]:
        """Each ruleset has exactly its quota of test pairs in every fold.

        A ruleset has `heldout_messages_per_ruleset` pairs in the fold that holds it out and
        `messages_per_other_fold` in each other fold; the build fails when a fold cannot supply
        them, so there is no shortfall to report.
        """
        counts = self._artifacts.test_pairs().group_by(Column.RULESET_ID, Column.FOLD).len()
        found_counts = {
            (ruleset, fold): size
            for ruleset, fold, size in counts.select(
                Column.RULESET_ID, Column.FOLD, SIZE
            ).iter_rows()
        }
        wrong = sorted(
            {
                f"{ruleset} in fold {fold}: {found_counts.get((ruleset, fold), 0)}, quota {quota}"
                for ruleset, held_out in self._artifacts.ruleset_partitions.select(
                    Column.RULESET_ID, Column.FOLD
                ).iter_rows()
                for fold in self._folds
                if (quota := self._settings.quota(held_out, fold))
                != found_counts.get((ruleset, fold), 0)
            }
        )
        return found(
            describe("(ruleset, fold) cell(s) off their quota of test pairs", pl.Series(wrong))
        )

    def _stratum_spread(self) -> Iterable[str | None]:
        per_fold = self._artifacts.ruleset_partitions.group_by(
            Column.LANGUAGE, Column.PLATFORM, Column.FOLD
        ).len()
        for (language, platform), group in per_fold.group_by(Column.LANGUAGE, Column.PLATFORM):
            counts = dict.fromkeys(self._folds, 0) | dict(
                zip(group[Column.FOLD], group[SIZE], strict=True)
            )
            if max(counts.values()) - min(counts.values()) > MAX_STRATUM_SPREAD:
                yield (
                    f"the {language}/{platform} rulesets are unevenly spread over the folds: "
                    f"{dict(sorted(counts.items()))}"
                )

    def _fold_sizes(self) -> Iterable[str | None]:
        counts = self._artifacts.test_pairs().group_by(Column.FOLD).len()
        tested = dict(zip(counts[Column.FOLD], counts[SIZE], strict=True))
        yield self._off_the_mean("test pairs", {fold: tested.get(fold, 0) for fold in self._folds})
        messages = (
            self._artifacts.assigned_source_messages().group_by(Column.LANGUAGE, Column.FOLD).len()
        )
        for language in Language:
            per_fold = dict(
                messages.filter(pl.col(Column.LANGUAGE) == language.value)
                .select(Column.FOLD, SIZE)
                .iter_rows()
            )
            yield self._off_the_mean(
                f"{language.value} messages", {fold: per_fold.get(fold, 0) for fold in self._folds}
            )

    def _off_the_mean(self, what: str, sizes: dict[int, int]) -> str | None:
        mean = fmean(sizes.values())
        tolerance = self._settings.fold_size_tolerance
        off = sorted(fold for fold, size in sizes.items() if abs(size - mean) > tolerance * mean)
        if not off:
            return None
        return (
            f"fold(s) {', '.join(map(str, off))} hold {what} further than {tolerance} "
            f"of the mean fold size {mean:.1f}: {dict(sorted(sizes.items()))}"
        )


def _share(rulesets: pl.DataFrame, language: Language) -> float:
    if rulesets.is_empty():
        return 0.0
    return rulesets.filter(pl.col(Column.LANGUAGE) == language).height / rulesets.height
