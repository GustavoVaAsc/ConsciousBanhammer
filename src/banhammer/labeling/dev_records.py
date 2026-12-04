"""Records of the owner's dev draw: the hidden key of each pair and the report (ids, counts)."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from banhammer.labeling.constants import PAIR_ID_PATTERN


class DevSource(StrEnum):
    """Where a pair of the dev draw came from: a uniform draw, or the pairs with a hit.

    The uniform half is an unbiased sample of the labelled pairs, which the owner needs to
    estimate how often the hit detector misses; the hit half is where it fired.
    """

    UNIFORM = "uniform"
    HIT = "hit"


class DevRecord(BaseModel):
    """Base of the dev records: frozen, no unknown keys."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class DevDrawId(DevRecord):
    """A pair of the tracked dev draw: its id and nothing else, so the file reveals no half."""

    pair_id: str = Field(pattern=PAIR_ID_PATTERN)


class DevStratum(DevRecord):
    """A pair of the dev draw and the half it came from, the hidden key of the item. Ids only."""

    pair_id: str
    source: DevSource


class DevReport(DevRecord):
    """The counts of a dev draw, never an id or a text.

    `labelled_pairs` are the pairs Stage 1 answered, those the minors guard flags included, and
    `unanswered_excluded` the pairs it labelled without an answer, which are left out; the pool of
    the draw is the answered pairs the guard does not flag, and `pairs_with_hit` counts those of
    them with at least one hit. `uniform` and `hit` are the pairs of each half, kept ones
    included, `kept` the pairs of an earlier draw that were kept and `added` the pairs this run
    drew, and `hit_short` is true when the hit half is smaller than asked for because too few
    pairs with a hit were left.

    `minor_excluded` is the labelled pairs the minors guard flagged and the draw never took, and
    `minor_withheld` the pairs of the frozen draw that it flags: their records stay in the draw,
    but they are left out of the exported items. Both are set by the export stage.
    `training_only_excluded` is the labelled pairs of training-only messages (D44), which are
    never tested and so never drawn.
    """

    size: int
    uniform: int
    hit: int
    hit_short: bool
    kept: int
    added: int
    labelled_pairs: int
    pairs_with_hit: int
    unanswered_excluded: int
    minor_excluded: int = 0
    minor_withheld: int = 0
    training_only_excluded: int = 0
