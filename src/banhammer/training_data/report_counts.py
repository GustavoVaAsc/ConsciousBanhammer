"""Counts the rows of a build into the report.

Functional module: stateless counting of rows and frames into the records of the report.
"""

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import polars as pl

from banhammer.training_data.constants import FOLD_ROLE_SEPARATOR, Column
from banhammer.training_data.example_factory import SourcedExample
from banhammer.training_data.label_resolver import ResolvedLabels
from banhammer.training_data.records import LeftOutCount, TrainingDataReport


@dataclass(frozen=True)
class BuildFacts:
    """What the report says besides the rows kept: the pairs, what was left out and the labels.

    `left_out` has one row per row of the long pairs table that was left out, with its `pair_id`
    and its `reason`.
    """

    pairs: int
    left_out: pl.DataFrame
    resolved: ResolvedLabels
    unlabelled_fraction: float
    dev_pairs: int
    synthetic_examples: int
    synthetic_minor_excluded: int


def count_by[ItemT](items: Iterable[ItemT], key: Callable[[ItemT], str]) -> dict[str, int]:
    """How many items there are per key, sorted by key."""
    return dict(sorted(Counter(key(item) for item in items).items()))


def left_out_counts(left_out: pl.DataFrame) -> dict[str, LeftOutCount]:
    """The pairs and rows left out per reason, sorted by reason."""
    grouped = left_out.group_by(Column.REASON).agg(
        pl.col(Column.PAIR_ID).n_unique().alias("pairs"), pl.len().alias("rows")
    )
    return {
        row[Column.REASON]: LeftOutCount(pairs=row["pairs"], rows=row["rows"])
        for row in grouped.sort(Column.REASON).iter_rows(named=True)
    }


def verdicts_by_fold_and_role(rows: Sequence[SourcedExample]) -> dict[str, dict[str, int]]:
    """The rows per verdict in each (fold, role) cell, keyed `<fold>/<role>`."""
    cells: dict[str, Counter[str]] = {}
    for item in rows:
        key = f"{item.example.fold}{FOLD_ROLE_SEPARATOR}{item.example.role.value}"
        cells.setdefault(key, Counter())[item.example.verdict.value] += 1
    return {key: dict(sorted(cells[key].items())) for key in sorted(cells)}


def build_report(rows: Sequence[SourcedExample], facts: BuildFacts) -> TrainingDataReport:
    """The report of a build that kept `rows`."""
    return TrainingDataReport(
        pairs=facts.pairs,
        rows=len(rows),
        rows_by_verdict=count_by(rows, lambda item: item.example.verdict.value),
        rows_by_fold=count_by(rows, lambda item: str(item.example.fold)),
        rows_by_role=count_by(rows, lambda item: item.example.role.value),
        rows_by_source=count_by(rows, lambda item: item.source),
        rows_by_label_origin=count_by(rows, lambda item: item.label_origin.value),
        verdicts_by_fold_and_role=verdicts_by_fold_and_role(rows),
        left_out=left_out_counts(facts.left_out),
        unlabelled_fraction=facts.unlabelled_fraction,
        dev_pairs=facts.dev_pairs,
        human_labelled_pairs=facts.resolved.human_labelled,
        human_disagreements=facts.resolved.human_disagreements,
        human_labels_without_pair=facts.resolved.human_without_pair,
        synthetic_examples=facts.synthetic_examples,
        synthetic_minor_excluded=facts.synthetic_minor_excluded,
    )
