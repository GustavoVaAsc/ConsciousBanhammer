"""Which pairs the hosted labelling covers, each with the hits Stage 1 found for it."""

from dataclasses import dataclass

import numpy as np
import polars as pl

from banhammer.labeling.constants import PAIR_ID_COLUMN
from banhammer.labeling.errors import StepAIncompleteError
from banhammer.labeling.hit_detector import HitReading
from banhammer.labeling.pair_items import seeded_subset
from banhammer.labeling.stage1_hits import Stage1Hits
from banhammer.labeling.verdict_prompt import VerdictItem


@dataclass(frozen=True)
class ScopedPair:
    """A pair to label: what the prompt shows of it and the rules Step A flagged for it."""

    item: VerdictItem
    hits: tuple[HitReading, ...]


class PairScope:
    """Chooses the pairs of a run from the pool and attaches their Step-A hits (D43).

    A full run covers every pair of the pool, in the order of the pool (ruleset, then pair id,
    so the provider's prompt cache sees one ruleset's prefix together), and stops when Stage 1
    has no hits for one: a pair it never labelled or left unanswered is not a pass, and Step A
    is never run here. A smoke run, with `pair_limit` set, draws that many pairs with a hit by
    seed from those Stage 1 answered and covers only them, in pool order; pairs without Stage-1
    hits are not its business, so it can follow a partial Stage-1 run.
    """

    def __init__(self, pair_limit: int | None, rng: np.random.Generator) -> None:
        """Take the smoke-test size (None for a full run) and the generator that draws it."""
        self._pair_limit = pair_limit
        self._rng = rng

    def select(self, items: pl.DataFrame, hits: Stage1Hits) -> list[ScopedPair]:
        """The pairs of `items` to label, each with its hits.

        `items` has the columns `pair_id`, `ruleset_id`, `parent_text` and `text`, one row per
        pair, in pool order.

        Raises:
            StepAIncompleteError: A full run, and Stage 1 has no hits for some pair of `items`.
                The message gives a count, never an id or a text (H12).
        """
        if self._pair_limit is None:
            _require_every_pair(items, hits)
            chosen = items
        else:
            with_hit = items.filter(pl.col(PAIR_ID_COLUMN).is_in(hits.pair_ids_with_a_hit))
            chosen = seeded_subset(with_hit, self._pair_limit, self._rng)
        return [_scoped(record, hits) for record in chosen.iter_rows(named=True)]


def _require_every_pair(items: pl.DataFrame, hits: Stage1Hits) -> None:
    missing = sum(hits.hits_of(pair_id) is None for pair_id in items[PAIR_ID_COLUMN])
    if missing:
        message = (
            f"{missing} of {items.height} pairs have no Step-A hits in the Stage-1 labels (Stage 1 "
            "never labelled them or left them unanswered): run labeling_stage1 first"
        )
        raise StepAIncompleteError(message)


def _scoped(record: dict[str, object], hits: Stage1Hits) -> ScopedPair:
    item = VerdictItem.from_row(record)
    return ScopedPair(item, hits.hits_of(item.pair_id) or ())
