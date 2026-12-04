"""One message seen through every view the minors guard reads (D44)."""

from functools import cached_property

from banhammer.messages.constants import (
    AGE_PATTERN,
    CP_NUMBER_PATTERN,
    CP_TERM_PATTERN,
    DE_AGE_PATTERN,
    DIRECT_CORE_PATTERN,
    GENERIC_PERSON_AGE_PATTERN,
    MINOR_CORE_PATTERN,
    MINOR_PATTERN,
    MINOR_SEXUAL_DIRECT_PATTERN,
    PERSON_AGE_PATTERN,
    REQUEST_CORE_PATTERN,
    REQUEST_GENERIC_AGE_PATTERN,
    REQUEST_NEAR_CP_PATTERN,
    REQUEST_PERSON_AGE_PATTERN,
    SEXUAL_CORE_PATTERN,
    SEXUAL_PATTERN,
    SPACED_AGE_PATTERN,
    WORD_AGE_PATTERN,
)
from banhammer.messages.text_cleaning import (
    alphanumeric_fold,
    fold_text,
    guard_skeleton,
    letters_only,
    lookalike_text,
    lookalike_words,
    skeleton_words,
    spelled_out_runs,
    word_fold,
)

CP_RUN = "cp"


class GuardText:
    """A message and the views of it the guard matches, each computed when first needed.

    The views undo the usual evasions in different ways: the folded text and the skeleton for
    terms with word boundaries, the letters of the text alone for the long direct cores, the runs
    of letters spelled out one by one for the short cores, the text with every non-alphanumeric
    removed for ages, and the words of the text, with digits kept or not, for requests. Each
    question the guard asks (`names_abuse_directly`, `has_minor_term`, ...) says which views it
    reads and nothing else is stored.
    """

    def __init__(self, text: str) -> None:
        """Wrap the raw `text`."""
        self._text = text

    @cached_property
    def _folded(self) -> str:
        return fold_text(self._text)

    @cached_property
    def _skeleton(self) -> str:
        return guard_skeleton(self._text)

    @cached_property
    def _spelled(self) -> tuple[str, ...]:
        return spelled_out_runs(self._text)

    @cached_property
    def _compact(self) -> str:
        return alphanumeric_fold(self._text)

    @cached_property
    def _words(self) -> str:
        return word_fold(self._text)

    @cached_property
    def _lookalike_words(self) -> str:
        return lookalike_words(self._text)

    @cached_property
    def _lookalike_text(self) -> str:
        return lookalike_text(self._text)

    @cached_property
    def _skeleton_words(self) -> str:
        return skeleton_words(self._text)

    @property
    def _term_views(self) -> tuple[str, str]:
        return (self._folded, self._skeleton)

    @property
    def _word_views(self) -> tuple[str, str]:
        return (self._words, self._lookalike_words)

    def names_abuse_directly(self) -> bool:
        """True when the message holds a direct term for child sexual abuse material."""
        return bool(DIRECT_CORE_PATTERN.search(letters_only(self._text))) or any(
            MINOR_SEXUAL_DIRECT_PATTERN.search(view) for view in self._term_views
        )

    def has_minor_term(self) -> bool:
        """True for a term for a minor, an age, or "de" followed by a number up to 17."""
        return (
            any(MINOR_PATTERN.search(view) for view in self._term_views)
            or any(MINOR_CORE_PATTERN.search(run) for run in self._spelled)
            or self.has_age()
            or any(DE_AGE_PATTERN.search(view) for view in self._word_views)
        )

    def has_sexual_term(self) -> bool:
        """True for a sexual term, whole or spelled out letter by letter."""
        return any(SEXUAL_PATTERN.search(view) for view in self._term_views) or any(
            SEXUAL_CORE_PATTERN.search(run) for run in self._spelled
        )

    def has_age(self) -> bool:
        """True for an age of 0 to 17 in digits or words, or the age of a person."""
        return (
            bool(AGE_PATTERN.search(self._compact))
            or any(
                pattern.search(view)
                for view in self._word_views
                for pattern in (SPACED_AGE_PATTERN, WORD_AGE_PATTERN, PERSON_AGE_PATTERN)
            )
            or bool(GENERIC_PERSON_AGE_PATTERN.search(self._lookalike_text))
        )

    def has_cp(self) -> bool:
        """True when `cp` is a word of the message, however it is spaced or spelled."""
        return any(CP_TERM_PATTERN.search(view) for view in self._word_views) or any(
            CP_RUN in run for run in self._spelled
        )

    def has_cp_followed_by_number(self) -> bool:
        """True for `cp` followed by a number of 0 to 17, with or without "de"."""
        return any(CP_NUMBER_PATTERN.search(view) for view in self._word_views)

    def requests_cp(self) -> bool:
        """True when a request verb stands within a few tokens of `cp`."""
        return any(
            CP_RUN in run and REQUEST_CORE_PATTERN.search(run) for run in self._spelled
        ) or any(
            REQUEST_NEAR_CP_PATTERN.search(view)
            for view in (*self._word_views, self._skeleton_words)
        )

    def requests_person_age(self) -> bool:
        """True when a request verb is followed within a few tokens by the age of a person."""
        return any(REQUEST_PERSON_AGE_PATTERN.search(view) for view in self._word_views) or bool(
            REQUEST_GENERIC_AGE_PATTERN.search(self._lookalike_text)
        )
