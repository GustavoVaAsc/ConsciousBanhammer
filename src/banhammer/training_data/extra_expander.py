"""Gives each extra example its training rows: every fold that does not hold its ruleset out."""

from collections.abc import Sequence

import polars as pl

from banhammer.core.constants import PAIR_ID_SEPARATOR, SYNTHETIC_CHANNEL_ID
from banhammer.core.text import clip
from banhammer.models import ExampleRole
from banhammer.training_data.constants import (
    SYNTHETIC_MESSAGE_PREFIX,
    SYNTHETIC_SOURCE,
    Column,
    LabelOrigin,
)
from banhammer.training_data.errors import TrainingDataBuildError
from banhammer.training_data.example_factory import ExampleDraft
from banhammer.training_data.records import ExtraExample


class ExtraExpander:
    """Expands extra examples into training drafts, in the folds the pairs table defines.

    The folds are those of the pairs table and the fold that holds a ruleset out is the one that
    has its held-out test rows, so an extra example is never a row of the fold that holds its
    ruleset out, never a test row, and never in a channel of the pool.
    """

    def __init__(self, pairs: pl.DataFrame) -> None:
        """Read the folds and the held-out fold of each ruleset from the pairs table."""
        self._folds = tuple(sorted(pairs[Column.FOLD].unique().to_list()))
        held_out = pairs.filter(pl.col(Column.RULESET_HELDOUT)).select(
            Column.RULESET_ID, Column.FOLD
        )
        self._held_out: dict[str, set[int]] = {}
        for ruleset_id, fold in held_out.unique().iter_rows():
            self._held_out.setdefault(ruleset_id, set()).add(fold)

    def drafts(self, extras: Sequence[ExtraExample]) -> list[ExampleDraft]:
        """The training drafts of `extras`, one per example and fold, in the order of `extras`.

        Raises:
            TrainingDataBuildError: An example names a ruleset that no pair holds out in exactly
                one fold, so the fold to keep it out of is not known.
        """
        return [
            self._draft(extra, fold)
            for extra in extras
            for fold in self._folds_of(extra.ruleset_id)
        ]

    def _folds_of(self, ruleset_id: str) -> list[int]:
        held_out = self._held_out.get(ruleset_id, set())
        if len(held_out) != 1:
            message = (
                f"ruleset {clip(ruleset_id)} is held out in {len(held_out)} folds of the pairs, "
                "not in exactly 1"
            )
            raise TrainingDataBuildError(message)
        return [fold for fold in self._folds if fold not in held_out]

    @staticmethod
    def _draft(extra: ExtraExample, fold: int) -> ExampleDraft:
        return ExampleDraft(
            pair_id=(
                f"{extra.ruleset_id}{PAIR_ID_SEPARATOR}{SYNTHETIC_MESSAGE_PREFIX}{extra.example_id}"
            ),
            ruleset_id=extra.ruleset_id,
            language=extra.language,
            fold=fold,
            role=ExampleRole.TRAIN,
            ruleset_heldout=False,
            message=extra.message,
            channel_id=SYNTHETIC_CHANNEL_ID,
            verdict=extra.verdict,
            severity=extra.severity,
            rule_ids=extra.rule_ids,
            inclusion_probability=1.0,
            source=SYNTHETIC_SOURCE,
            label_origin=LabelOrigin.SYNTHETIC,
        )
