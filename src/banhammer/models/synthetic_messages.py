"""Synthetic message inputs with a given length distribution, for the throughput benchmark."""

from dataclasses import dataclass

import numpy as np

from banhammer.core.constants import SEVERITIES, Verdict
from banhammer.models.constants import SPECIAL_POSITIONS
from banhammer.models.errors import InputTooLongError
from banhammer.models.records import EncodedMessage, MessageLabels
from banhammer.models.settings import BenchmarkSettings


@dataclass(frozen=True)
class TokenSpace:
    """The ids of an encoder: its vocabulary size, its special ids and the two that frame input.

    Synthetic content is drawn from the ids that are not special.
    """

    vocab_size: int
    special_ids: frozenset[int]
    start_id: int
    end_id: int


class SyntheticMessages:
    """Draws random token ids whose segment lengths follow `benchmark.lengths`.

    An input is laid out as the real one: the start id, the parent, the message, two end ids,
    the rule item and a last end id. The items of a message share the parent and the message and
    differ in the rule. As in the real builder the rule is never cut: the parent shrinks first,
    then the message loses tokens from its end, and a rule that leaves no room for one message
    token is an error. Content ids are never special ids. The ids are random, so the benchmark
    measures speed and memory, never quality.
    """

    def __init__(
        self,
        settings: BenchmarkSettings,
        token_space: TokenSpace,
        max_length: int,
        rng: np.random.Generator,
    ) -> None:
        """Take the lengths and label share, the ids to draw from, the window and the generator."""
        self._settings = settings
        self._space = token_space
        self._max_length = max_length
        self._rng = rng
        self._content_ids = np.setdiff1d(
            np.arange(token_space.vocab_size), np.fromiter(token_space.special_ids, dtype=np.int64)
        )

    def draw(self, count: int, items_per_message: int) -> list[EncodedMessage]:
        """`count` labelled messages with `items_per_message` inputs each.

        Raises:
            InputTooLongError: A drawn rule item leaves no room for a message token.
        """
        return [self._message(items_per_message) for _ in range(count)]

    def _message(self, items: int) -> EncodedMessage:
        lengths = self._settings.lengths
        rules = [self._pick(lengths.rule) for _ in range(items)]
        room = self._max_length - SPECIAL_POSITIONS - max(rules) - 1
        if room < 0:
            reason = f"a rule of {max(rules)} tokens leaves no room in {self._max_length}"
            raise InputTooLongError(reason)
        parent = self._tokens(min(self._pick(lengths.parent), room))
        message = self._tokens(max(min(self._pick(lengths.message), room + 1 - len(parent)), 1))
        start, end = self._space.start_id, self._space.end_id
        item_ids = tuple(
            (start, *parent, *message, end, end, *self._tokens(rule), end) for rule in rules
        )
        return EncodedMessage(item_ids=item_ids, labels=self._labels(items))

    def _labels(self, items: int) -> MessageLabels:
        violations = self._rng.random(items) < self._settings.violation_share
        severities = np.where(violations, self._rng.integers(1, len(SEVERITIES), items), 0)
        return MessageLabels(
            violations=tuple(bool(flag) for flag in violations),
            severities=tuple(int(severity) for severity in severities),
            verdict=list(Verdict)[int(self._rng.integers(len(Verdict)))],
        )

    def _pick(self, lengths: tuple[int, ...]) -> int:
        return lengths[int(self._rng.integers(len(lengths)))]

    def _tokens(self, count: int) -> tuple[int, ...]:
        drawn = self._content_ids[self._rng.integers(len(self._content_ids), size=count)]
        return tuple(int(token) for token in drawn)
