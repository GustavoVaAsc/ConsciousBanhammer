"""One label per pair: the owner's if there is one, else the lead model's (D43)."""

from collections.abc import Mapping
from dataclasses import dataclass

import polars as pl

from banhammer.core.records import HumanVerdictLabel
from banhammer.training_data.constants import (
    LABEL_COLUMN_TYPES,
    Column,
    LabelOrigin,
    LeftOutReason,
)

LABEL_SCHEMA = pl.Schema(LABEL_COLUMN_TYPES)
LABEL_COLUMNS = tuple(LABEL_SCHEMA.names())


@dataclass(frozen=True)
class ResolvedLabels:
    """The labelled pairs, the pairs left without a label and why, and what the owner changed.

    `labels` has `pair_id`, `verdict`, `severity`, `rule_ids` and `label_origin`; `unlabelled` has
    `pair_id` and `reason`. `human_disagreements` counts the pairs whose owner label has another
    verdict than the lead's label, and `human_without_pair` the owner labels of no asked pair.
    """

    labels: pl.DataFrame
    unlabelled: pl.DataFrame
    human_labelled: int
    human_disagreements: int
    human_without_pair: int


class PairLabelResolver:
    """Resolves the label of each pair from the Step-B labels and the owner's labels.

    The label of a pair is the owner's when the owner gave one that is not "can't judge", and
    otherwise the lead model's. A pair with neither is unlabelled: `lead_failed` when the lead
    refused or failed it, `no_label` when the Step-B labels have no row for it. It is never a V0,
    because only a pair with no Step-A hit is, and Step B has already labelled those as such.
    """

    def __init__(self, silver: pl.DataFrame, human: Mapping[str, HumanVerdictLabel]) -> None:
        """Take the Step-B labels frame and the owner's labels in force, by pair id."""
        self._silver = silver
        self._human = human

    def resolve(self, pair_ids: pl.Series) -> ResolvedLabels:
        """The label of every distinct pair of `pair_ids` that has one, and why the rest do not."""
        asked = pl.DataFrame({Column.PAIR_ID: pair_ids}).unique(maintain_order=True)
        owner = self._owner_labels()
        lead = self._lead_labels().join(asked, on=Column.PAIR_ID, how="semi")
        owned = owner.join(asked, on=Column.PAIR_ID, how="semi")
        kept = lead.join(owned.select(Column.PAIR_ID), on=Column.PAIR_ID, how="anti")
        labels = pl.concat(
            [
                owned.with_columns(pl.lit(LabelOrigin.HUMAN.value).alias(Column.LABEL_ORIGIN)),
                kept.with_columns(pl.lit(LabelOrigin.LEAD.value).alias(Column.LABEL_ORIGIN)),
            ]
        )
        return ResolvedLabels(
            labels=labels,
            unlabelled=self._unlabelled(asked, labels),
            human_labelled=owned.height,
            human_disagreements=self._disagreements(owned, lead),
            human_without_pair=owner.height - owned.height,
        )

    def _owner_labels(self) -> pl.DataFrame:
        rows = [
            {
                Column.PAIR_ID: label.pair_id,
                Column.VERDICT: label.verdict.value,
                Column.SEVERITY: label.severity,
                Column.RULE_IDS: list(label.rule_ids),
            }
            for label in self._human.values()
            if label.verdict is not None
        ]
        return pl.DataFrame(rows, schema=LABEL_SCHEMA)

    def _lead_labels(self) -> pl.DataFrame:
        return self._silver.filter(pl.col(Column.VERDICT).is_not_null()).select(LABEL_COLUMNS)

    def _unlabelled(self, asked: pl.DataFrame, labels: pl.DataFrame) -> pl.DataFrame:
        failed = self._silver.filter(pl.col(Column.VERDICT).is_null()).select(Column.PAIR_ID)
        left = asked.join(labels.select(Column.PAIR_ID), on=Column.PAIR_ID, how="anti")
        reason = (
            pl.when(pl.col(Column.PAIR_ID).is_in(failed[Column.PAIR_ID].implode()))
            .then(pl.lit(LeftOutReason.LEAD_FAILED.value))
            .otherwise(pl.lit(LeftOutReason.NO_LABEL.value))
        )
        return left.with_columns(reason.alias(Column.REASON))

    @staticmethod
    def _disagreements(owned: pl.DataFrame, lead: pl.DataFrame) -> int:
        compared = owned.join(
            lead.select(Column.PAIR_ID, pl.col(Column.VERDICT).alias(Column.LEAD_VERDICT)),
            on=Column.PAIR_ID,
            how="inner",
        )
        return compared.filter(pl.col(Column.VERDICT) != pl.col(Column.LEAD_VERDICT)).height
