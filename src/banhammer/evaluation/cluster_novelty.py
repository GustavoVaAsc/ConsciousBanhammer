"""The `cluster_novelty` slice of the pooled predictions: new clusters, fold by fold (D42, D38)."""

import logging

import polars as pl

from banhammer.evaluation.constants import (
    ClusterColumn,
    ClusterNovelty,
    Column,
    FoldColumn,
    Split,
)
from banhammer.evaluation.errors import InvalidFrameError

ROW = "row"
RULESET_FOLD = "ruleset_fold"
SEEN = "seen"
LABEL = "novelty_label"
ID_EXAMPLES = 3

logger = logging.getLogger(__name__)


class NoveltyLabeller:
    """Marks each held-out pair as on a new cluster or a seen one, in the fold that holds it out.

    A rule's cluster is new in a fold when no ruleset outside the fold has a rule of that
    cluster, so the fold's training set has never met it (proposal 4.2). Each ruleset is held out
    in one fold, so the training clusters differ from fold to fold and the label depends on the
    fold of the pair. Seen pairs and held-out pairs without a gold rule have no novelty.
    """

    def __init__(self, rule_clusters: pl.DataFrame, ruleset_folds: pl.DataFrame) -> None:
        """Take the cluster of each rule and the fold that holds each ruleset out.

        Args:
            rule_clusters: `ruleset_id`, `rule_id` and `cluster_id` of every rule.
            ruleset_folds: `ruleset_id` and the `fold` that holds the ruleset out.

        Raises:
            InvalidFrameError: A rule has two clusters, or `ruleset_folds` lacks `fold`.
        """
        if FoldColumn.FOLD not in ruleset_folds.columns:
            message = f"the ruleset folds have no {FoldColumn.FOLD.value} column"
            raise InvalidFrameError(message)
        keys = rule_clusters.select(ClusterColumn.RULESET_ID, ClusterColumn.RULE_ID)
        if keys.is_duplicated().any():
            message = "a (ruleset_id, rule_id) pair is listed more than once in the clusters"
            raise InvalidFrameError(message)
        self._rule_clusters = rule_clusters.select(*ClusterColumn)
        self._ruleset_folds = ruleset_folds.select(
            ClusterColumn.RULESET_ID, pl.col(FoldColumn.FOLD).alias(RULESET_FOLD)
        )
        self._cluster_folds = (
            self._rule_clusters.join(self._ruleset_folds, on=ClusterColumn.RULESET_ID)
            .select(ClusterColumn.CLUSTER_ID, RULESET_FOLD)
            .unique()
        )

    def label(self, frame: pl.DataFrame) -> pl.DataFrame:
        """`frame` with the `cluster_novelty` column set, in the order of its rows.

        Raises:
            InvalidFrameError: A held-out pair names a ruleset without a fold, is in a fold that
                does not hold its ruleset out, or has a gold rule the clusters do not list.
        """
        indexed = frame.with_row_index(ROW)
        candidates = indexed.filter(
            pl.col(Column.SPLIT) == Split.HELD_OUT, pl.col(Column.GOLD_RULE).is_not_null()
        ).select(ROW, Column.PAIR_ID, Column.RULESET_ID, Column.GOLD_RULE, FoldColumn.FOLD)
        self._require_held_out_in_fold(candidates)
        with_cluster = self._with_cluster(candidates)
        seen = (
            with_cluster.join(self._cluster_folds, on=ClusterColumn.CLUSTER_ID)
            .group_by(ROW)
            .agg((pl.col(RULESET_FOLD) != pl.col(FoldColumn.FOLD)).any().alias(SEEN))
        )
        novelty = with_cluster.join(seen, on=ROW, how="left").select(
            ROW,
            pl.when(pl.col(SEEN))
            .then(pl.lit(ClusterNovelty.SEEN_CLUSTER.value))
            .otherwise(pl.lit(ClusterNovelty.NEW_CLUSTER.value))
            .alias(LABEL),
        )
        return (
            indexed.join(novelty, on=ROW, how="left", maintain_order="left")
            .with_columns(pl.col(LABEL).alias(Column.CLUSTER_NOVELTY))
            .drop(ROW, LABEL)
        )

    def new_cluster_counts(self, labelled: pl.DataFrame) -> dict[int, int]:
        """The held-out pairs on a new cluster in each fold; warns about a fold with none.

        `labelled` is the output of `label`. A fold without a pair on a new cluster has an empty
        `new_cluster` slice, so its generalization to new clusters is not measured (D42).
        """
        held_out = labelled.filter(pl.col(Column.SPLIT) == Split.HELD_OUT)
        new = held_out.filter(pl.col(Column.CLUSTER_NOVELTY) == ClusterNovelty.NEW_CLUSTER.value)
        counts = dict(new.group_by(FoldColumn.FOLD).len().iter_rows())
        per_fold = {
            fold: counts.get(fold, 0) for fold in sorted(held_out[FoldColumn.FOLD].unique())
        }
        empty = [fold for fold, count in per_fold.items() if count == 0]
        if empty:
            logger.warning("no held-out pair on a new cluster in fold(s) %s", empty)
        return per_fold

    def _require_held_out_in_fold(self, candidates: pl.DataFrame) -> None:
        held = candidates.join(self._ruleset_folds, on=ClusterColumn.RULESET_ID, how="left")
        without_fold = held.filter(pl.col(RULESET_FOLD).is_null())
        _raise_on(without_fold, "ruleset(s) without a fold", Column.RULESET_ID)
        elsewhere = held.filter(pl.col(RULESET_FOLD) != pl.col(FoldColumn.FOLD))
        _raise_on(
            elsewhere,
            "pair(s) in a fold other than the one the ruleset is held out in",
            Column.PAIR_ID,
        )

    def _with_cluster(self, candidates: pl.DataFrame) -> pl.DataFrame:
        joined = candidates.join(
            self._rule_clusters,
            left_on=[Column.RULESET_ID, Column.GOLD_RULE],
            right_on=[ClusterColumn.RULESET_ID, ClusterColumn.RULE_ID],
            how="left",
        )
        _raise_on(
            joined.filter(pl.col(ClusterColumn.CLUSTER_ID).is_null()),
            "gold rule(s) the clusters do not list",
            Column.GOLD_RULE,
        )
        return joined


def _raise_on(offenders: pl.DataFrame, what: str, key: str) -> None:
    if offenders.is_empty():
        return
    examples = ", ".join(str(value) for value in offenders[key].unique().sort().head(ID_EXAMPLES))
    message = f"{offenders.height} {what}, e.g. {examples}"
    raise InvalidFrameError(message)
