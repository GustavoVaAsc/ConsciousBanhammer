"""The owner's spot-check queue: where the two models differ, what the lead left out, a sample."""

from collections.abc import Callable, Sequence

import numpy as np

from banhammer.labeling.constants import SpotCheckGroup
from banhammer.labeling.stepb_labelling_records import PairLabel, SpotCheckItem


class SpotCheckQueue:
    """Orders the pairs the owner should look at first, in four groups.

    1. The pairs whose verdicts differ.
    2. The pairs with the same verdict but another severity or other cited rules.
    3. The pairs the lead model refused or failed, which have no label.
    4. A sample of `agreed_sample_size` of the pairs the models agree on in verdict, severity and
       cited rules, drawn with the generator, so the owner can check that agreement is not a
       shared mistake.

    Within each of the first three groups the pairs go by the gap between the two verdicts, the
    wider first, then the gap of severity, then the number of rules only one model cites, then
    the pair id. A pair with no hit rule needed no call, and a pair only the second model failed
    has a label and nothing to compare, so neither is queued; both are in the labels with their
    state. The queue holds ids and ranks only.
    """

    def __init__(self, agreed_sample_size: int, rng: np.random.Generator) -> None:
        """Take the size of the agreed sample and the generator that draws it."""
        self._agreed_sample_size = agreed_sample_size
        self._rng = rng

    def build(self, labels: Sequence[PairLabel]) -> tuple[SpotCheckItem, ...]:
        """The queue for `labels`, with ranks from 1."""
        asked = [label for label in labels if label.hit_rule_ids]
        ordered = [
            *_group(asked, SpotCheckGroup.DISAGREE, lambda label: label.agree is False),
            *_group(asked, SpotCheckGroup.DETAIL_DIFFERS, _only_the_detail_differs),
            *_group(asked, SpotCheckGroup.UNLABELLED, lambda label: label.verdict is None),
            *self._sample(asked),
        ]
        return tuple(
            SpotCheckItem(pair_id=pair_id, group=group, rank=rank)
            for rank, (pair_id, group) in enumerate(ordered, start=1)
        )

    def _sample(self, asked: Sequence[PairLabel]) -> list[tuple[str, SpotCheckGroup]]:
        agreed = sorted(label.pair_id for label in asked if label.fully_agree)
        drawn = self._rng.permutation(len(agreed))[: self._agreed_sample_size]
        return [(agreed[int(index)], SpotCheckGroup.AGREE) for index in drawn]


def _only_the_detail_differs(label: PairLabel) -> bool:
    return label.agree is True and not label.fully_agree


def _group(
    asked: Sequence[PairLabel], group: SpotCheckGroup, member: Callable[[PairLabel], bool]
) -> list[tuple[str, SpotCheckGroup]]:
    return [(label.pair_id, group) for label in sorted(asked, key=_widest_first) if member(label)]


def _widest_first(label: PairLabel) -> tuple[int, int, int, str]:
    return (
        -(label.verdict_gap or 0),
        -(label.severity_gap or 0),
        -(label.rule_gap or 0),
        label.pair_id,
    )
