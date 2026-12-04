"""The two limits on items a judge leaves unanswered, shared by every labelling step."""

from banhammer.labeling.errors import InvalidShareError, InvalidStreakError


class UnansweredGuard:
    """Stops a run whose judge or prompt fails too many items: in a row, or in all.

    - `max_consecutive` unanswered items in a row (`InvalidStreakError`).
    - The unanswered items so far are more than `max_share` of all `total` items
      (`InvalidShareError`). Items still to be judged can only add to the unanswered ones, so
      once this holds the share of the finished run is above the limit whatever the rest answers:
      stopping now is the failure of the end of the run, reached earlier, and it catches a judge
      that fails every other call, which never makes a streak. The rule needs no minimum sample,
      because the count is against the items of the whole frame.

    One guard serves one run: it counts the items it is told about.
    """

    def __init__(
        self, total: int, max_consecutive: int, max_share: float, subject: str, remedy: str
    ) -> None:
        """Take the number of items, the two limits, what the items are called and what to check.

        `subject` is the plural noun of the items in the messages ("pairs"); `remedy` is the
        advice that follows the count in the error of a streak.
        """
        self._total = total
        self._max_consecutive = max_consecutive
        self._max_share = max_share
        self._subject = subject
        self._remedy = remedy
        self._streak = 0
        self._unanswered = 0

    def record(self, *, unanswered: bool) -> None:
        """Count one more item, and stop the run if a limit is passed.

        Raises:
            InvalidStreakError: `max_consecutive` items in a row were left unanswered.
            InvalidShareError: The unanswered items are above `max_share` of all.
        """
        self._streak = self._streak + 1 if unanswered else 0
        self._unanswered += unanswered
        if self._streak >= self._max_consecutive:
            message = (
                f"{self._streak} {self._subject} in a row were refused or failed "
                f"(labeling.max_consecutive_invalid is {self._max_consecutive}): {self._remedy}. "
                "Nothing was written, and the answers already stored stay in the cache"
            )
            raise InvalidStreakError(message)
        if self._unanswered / self._total > self._max_share:
            message = (
                f"{self._unanswered} of {self._total} {self._subject} were refused or failed, "
                f"above labeling.max_invalid_share {self._max_share:g}, so the share cannot "
                "fall back under it: the judge, the prompt or the schema is wrong. Nothing was "
                "written, and the answers already stored stay in the cache"
            )
            raise InvalidShareError(message)
