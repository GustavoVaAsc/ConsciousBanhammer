"""The screen that keeps some synthetic examples from ever being sent to the hosted panel."""

from collections.abc import Sequence
from dataclasses import dataclass

from banhammer.core.constants import CHAT_TEMPLATE_MARKERS
from banhammer.labeling.constants import ScreenReason
from banhammer.labeling.pair_scope import ScopedPair
from banhammer.labeling.synthetic_records import SyntheticExample
from banhammer.labeling.synthetic_scope import SyntheticScope
from banhammer.messages import MinorSexualGuard


@dataclass(frozen=True)
class ScreenedOut:
    """A synthetic example the screen left out, and why."""

    example: SyntheticExample
    reason: ScreenReason


@dataclass(frozen=True)
class Screening:
    """The examples that may be sent with their pairs, and those left out, each in file order."""

    sendable: tuple[SyntheticExample, ...]
    pairs: tuple[ScopedPair, ...]
    screened_out: tuple[ScreenedOut, ...]


class SyntheticScreen:
    """Finds the synthetic examples that must never reach the hosted panel.

    It also builds the pairs of the examples that may be sent. Two checks, over the message and
    the parent of each example, run before any call. The minors guard (D44, the one
    `MinorPairScreen` and the mining use) flags content that joins sexual terms and minors, and a
    flagged example is `minor_excluded`; it takes precedence. An example whose text holds a
    chat-template marker or a rule id of its own ruleset is `suspected_injection`: it addresses
    the judge instead of being judged. Nothing else is filtered: verdict tokens and JSON keys
    are legitimate content of a message. The screen returns examples and reasons for the stage
    to count ids only, so a flagged text never reaches a log or a report (H12).
    """

    def __init__(self, guard: MinorSexualGuard, scope: SyntheticScope) -> None:
        """Screen with `guard`; `scope` knows the rules of each ruleset and builds the pairs."""
        self._guard = guard
        self._scope = scope

    def split(self, examples: Sequence[SyntheticExample]) -> Screening:
        """The pairs of the examples that may be sent, and the examples left out with a reason.

        Raises:
            SyntheticExampleError: Some examples name a ruleset or a rule that is not in the
                corpus (from `SyntheticScope`); this is checked for all of them, sent or not.
        """
        pairs = self._scope.pairs(examples)
        messages = self._guard.flags([example.message for example in examples])
        parents = self._guard.flags([example.parent or "" for example in examples])
        sendable: list[SyntheticExample] = []
        sendable_pairs: list[ScopedPair] = []
        left_out: list[ScreenedOut] = []
        for example, pair, in_message, in_parent in zip(
            examples, pairs, messages, parents, strict=True
        ):
            reason = self._reason(example, minor=bool(in_message or in_parent))
            if reason is None:
                sendable.append(example)
                sendable_pairs.append(pair)
            else:
                left_out.append(ScreenedOut(example, reason))
        return Screening(tuple(sendable), tuple(sendable_pairs), tuple(left_out))

    def _reason(self, example: SyntheticExample, *, minor: bool) -> ScreenReason | None:
        if minor:
            return ScreenReason.MINOR_EXCLUDED
        text = f"{example.message}\n{example.parent or ''}".lower()
        if any(marker in text for marker in CHAT_TEMPLATE_MARKERS) or any(
            rule_id.lower() in text for rule_id in self._scope.rule_ids(example.ruleset_id)
        ):
            return ScreenReason.SUSPECTED_INJECTION
        return None
