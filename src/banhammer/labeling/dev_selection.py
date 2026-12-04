"""The pairs of the owner's dev draw that carry a usable label, for the scored steps (D43)."""

from collections.abc import Mapping, Sequence

import polars as pl

from banhammer.core.constants import Verdict
from banhammer.core.records import HumanVerdictLabel
from banhammer.labeling.constants import PAIR_ID_COLUMN, RULESET_ID_COLUMN
from banhammer.labeling.dev_records import DevSource, DevStratum
from banhammer.labeling.errors import HitBakeoffInputError


class LabelledDraw:
    """The dev draw split by what the owner did with each pair: labelled, skipped, or nothing.

    `labels` holds the resolved record of each pair the owner has a record for (the last record
    of a pair is in force, see `HumanLabelReader`). A pair whose record is "can't judge" is
    skipped and one without a record is unlabelled; neither is asked about. `labelled` are the
    other pair ids, sorted.
    """

    def __init__(self, draw: Sequence[DevStratum], labels: Mapping[str, HumanVerdictLabel]) -> None:
        """Split `draw` by `labels`.

        Raises:
            HitBakeoffInputError: No pair of the draw has a label. The message gives counts.
        """
        self._labels = labels
        self.halves = {stratum.pair_id: stratum.source for stratum in draw}
        self.skipped_pairs = sum(self._is_skipped(pair_id) for pair_id in self.halves)
        self.labelled = tuple(
            sorted(pair_id for pair_id in self.halves if self._is_labelled(pair_id))
        )
        self.unlabelled_pairs = len(self.halves) - len(self.labelled) - self.skipped_pairs
        if not self.labelled:
            message = (
                f"no pair of the dev draw has an owner label (the draw has {len(self.halves)} "
                "pairs): check that labeling_dev_export ran and that the file of the owner's "
                "labels is in the directory dev_export.draw_dir"
            )
            raise HitBakeoffInputError(message)

    @property
    def draw_pairs(self) -> int:
        """The number of pairs of the draw."""
        return len(self.halves)

    def half_of(self, pair_id: str) -> DevSource:
        """The dev half `pair_id` was drawn in."""
        return self.halves[pair_id]

    def verdict_of(self, pair_id: str) -> Verdict:
        """The owner's verdict on the labelled pair `pair_id`.

        Raises:
            HitBakeoffInputError: The pair has no verdict, because it is skipped or has no record.
        """
        verdict = self._labels[pair_id].verdict if pair_id in self._labels else None
        if verdict is None:
            message = "a pair without an owner verdict has no verdict to read"
            raise HitBakeoffInputError(message)
        return verdict

    def rule_ids_of(self, pair_id: str) -> tuple[str, ...]:
        """The rule ids the owner cited for `pair_id`, primary first; none for a V0 pair."""
        return self._labels[pair_id].rule_ids

    def is_violation(self, pair_id: str) -> bool:
        """True when the owner's verdict on `pair_id` is not V0."""
        return self._labels[pair_id].verdict is not Verdict.V0

    def ordered(self, items: pl.DataFrame) -> pl.DataFrame:
        """The rows of `items` for the labelled pairs, sorted by ruleset and pair id.

        Raises:
            HitBakeoffInputError: A labelled pair is not in `items`. The message gives a count.
        """
        chosen = items.filter(pl.col(PAIR_ID_COLUMN).is_in(self.labelled))
        missing = len(self.labelled) - chosen.height
        if missing:
            message = f"{missing} pair(s) of the dev draw with an owner label are not in the pairs"
            raise HitBakeoffInputError(message)
        return chosen.sort(RULESET_ID_COLUMN, PAIR_ID_COLUMN)

    def _is_skipped(self, pair_id: str) -> bool:
        return pair_id in self._labels and self._labels[pair_id].skipped

    def _is_labelled(self, pair_id: str) -> bool:
        return pair_id in self._labels and not self._labels[pair_id].skipped
