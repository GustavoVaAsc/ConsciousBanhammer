"""Early stopping on a validation score that should go up (D26, D30)."""

import math


class EarlyStopping:
    """Counts the epochs since the validation score last improved, and says when to stop.

    A score improves when it is above the best so far by more than `min_delta`; the first score
    always counts. An undefined score (`nan`) never improves on a defined one, so an epoch whose
    metric is undefined cannot become the best, but a first epoch of `nan` is kept until
    something better comes. Stopping is when `patience` epochs in a row did not improve.
    """

    def __init__(self, patience: int, min_delta: float) -> None:
        """Take the number of epochs to wait and the smallest gain that counts."""
        self._patience = patience
        self._min_delta = min_delta
        self._best: float | None = None
        self._stale_epochs = 0

    @property
    def best_score(self) -> float:
        """The best score so far, `nan` before the first update or while only `nan` was seen."""
        return math.nan if self._best is None else self._best

    @property
    def should_stop(self) -> bool:
        """Whether `patience` epochs in a row have not improved."""
        return self._stale_epochs >= self._patience

    def update(self, score: float) -> bool:
        """Record the score of an epoch; true if it is the best so far."""
        improved = self._best is None or (
            not math.isnan(score) and score > self._reference() + self._min_delta
        )
        if improved:
            self._best = score
            self._stale_epochs = 0
        else:
            self._stale_epochs += 1
        return improved

    def _reference(self) -> float:
        return -math.inf if self._best is None or math.isnan(self._best) else self._best
