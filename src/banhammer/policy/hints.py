"""Reads the free-text sanction hint of a rule as a sanction."""

from collections.abc import Mapping
from types import MappingProxyType

from banhammer.core.sanctions import Sanction
from banhammer.core.text import clip
from banhammer.policy.errors import UnknownSanctionHintError


class SanctionHintReader:
    """Maps the free text of a rule's `sanction_hint` to the sanction it states (proposal 5.3).

    The phrases come from `policy.hint_actions`, written in the normal form of `normalize`; the
    reader compares a hint in that form, so case and spacing do not matter. A hint with no
    phrase is an error and is never guessed.
    """

    def __init__(self, actions: Mapping[str, Sanction]) -> None:
        """Take the phrase-to-sanction table, with phrases already in normal form."""
        self._actions = MappingProxyType(dict(actions))

    @staticmethod
    def normalize(text: str) -> str:
        """The normal form of a hint phrase: case-folded, with single spaces and no padding."""
        return " ".join(text.casefold().split())

    def read(self, hint: str) -> Sanction:
        """The sanction `hint` states.

        Raises:
            UnknownSanctionHintError: No phrase of the table matches the hint.
        """
        sanction = self._actions.get(self.normalize(hint))
        if sanction is None:
            message = f"sanction hint {clip(hint)} has no entry in policy.hint_actions"
            raise UnknownSanctionHintError(message)
        return sanction
