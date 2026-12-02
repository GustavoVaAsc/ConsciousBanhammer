"""The messages of the pool that pairing must not pair, as the flags of another stage name them.

Pairing does not know where the flags come from: the stage that wires it reads them and hands
over two sets of message ids. A flag source must name every message of the pool and nothing
else, so a message with no flag is an error and never a silent default (D28).
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Self

import polars as pl

from banhammer.pairing.constants import EXAMPLE_LIMIT, Column
from banhammer.pairing.errors import ExclusionCoverageError


@dataclass(frozen=True)
class MessageExclusions:
    """The ids a flag source has a label for, and those it says pairing must leave out.

    `judged_ids` holds every message the source flagged, whatever the flag (a null flag counts:
    it means unknown, and the message stays). `excluded_ids` is the subset to leave out.
    """

    judged_ids: frozenset[str]
    excluded_ids: frozenset[str]

    @classmethod
    def from_labels(cls, labels: Mapping[str, str | None], excluded_label: str) -> Self:
        """Exclude the messages whose label is `excluded_label`; a null label is not excluded."""
        return cls(
            judged_ids=frozenset(labels),
            excluded_ids=frozenset(
                message_id for message_id, label in labels.items() if label == excluded_label
            ),
        )

    def is_excluded(self) -> pl.Expr:
        """A boolean expression that is true for the rows of `message_id` to leave out."""
        return pl.col(Column.MESSAGE_ID).is_in(_series(self.excluded_ids).implode())

    def unjudged(self, pool_ids: Iterable[str]) -> frozenset[str]:
        """The ids of `pool_ids` that have no flag."""
        return frozenset(pool_ids) - self.judged_ids

    def stray(self, pool_ids: Iterable[str]) -> frozenset[str]:
        """The flagged ids that are not in `pool_ids`."""
        return self.judged_ids - frozenset(pool_ids)

    def require_covering(self, pool_ids: Iterable[str]) -> None:
        """Fail unless the flags name exactly the messages of `pool_ids`.

        Raises:
            ExclusionCoverageError: A pool message has no flag, or a flag names a message that is
                not in the pool. The message gives counts and a few ids, never text.
        """
        pool = frozenset(pool_ids)
        problems = [
            f"{len(ids)} {what}, e.g. {', '.join(sorted(ids)[:EXAMPLE_LIMIT])}"
            for what, ids in (
                ("pool message(s) without a command flag", self.unjudged(pool)),
                ("command flag(s) for messages absent from the pool", self.stray(pool)),
            )
            if ids
        ]
        if problems:
            message = "the command flags do not cover the pool exactly: " + "; ".join(problems)
            raise ExclusionCoverageError(message)


def _series(ids: Iterable[str]) -> pl.Series:
    return pl.Series(sorted(ids), dtype=pl.String)
