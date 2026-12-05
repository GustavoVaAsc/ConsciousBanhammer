"""The input layout of the cross-encoder and the flat baseline (doc 4.5, D16, D25)."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from tokenizers import Encoding

from banhammer.models.constants import (
    CONTEXT_MARKER,
    MESSAGE_MARKER,
    RULE_EXCEPTIONS_MARKER,
    RULE_FIELD_SEPARATOR,
    RULE_SCOPE_MARKER,
)
from banhammer.models.errors import InputTooLongError, MissingPadTokenError
from banhammer.models.records import EncodedMessage, MessageLabels, MessageText, RuleItem
from banhammer.models.settings import InputLayoutSettings

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerFast


@dataclass(frozen=True)
class InputCuts:
    """What the window cut from one message: the end of its text, tokens of its parent, or both."""

    message_cut: bool
    parent_cut: bool


class InputBuilder:
    """Turns a message, its parent and the rule items into token ids, one input per item.

    Each input is `Context: <parent tail> Message: <target>` as the first segment and the rule
    item (text, scope, exceptions) as the second, joined by the tokenizer's own pair template, so
    the special tokens fit the encoder (`<s> A </s></s> B </s>` for XLM-R). The markers are plain
    text, not new tokens (doc 4.5). Truncation, in order: the parent keeps its last
    `context_max_tokens` tokens; if the input is still over `max_length`, the message loses tokens
    from its end; only when the message would keep no token does the parent give up more tokens
    from its start, and the context is dropped if nothing is left of it. The rule item is never
    cut. The tokenizer must be a fast one, whose `tokenizers` backend does the merging.
    """

    def __init__(self, tokenizer: "PreTrainedTokenizerFast", layout: InputLayoutSettings) -> None:
        """Take a fast tokenizer (a local snapshot's, or a tiny one in tests) and the budgets.

        Raises:
            MissingPadTokenError: The tokenizer has no padding token.
        """
        if tokenizer.pad_token_id is None:
            message = "the tokenizer has no padding token"
            raise MissingPadTokenError(message)
        self._backend = tokenizer.backend_tokenizer
        self._layout = layout
        self.pad_token_id: int = tokenizer.pad_token_id
        self._pair_specials = tokenizer.num_special_tokens_to_add(pair=True)
        self._single_specials = tokenizer.num_special_tokens_to_add(pair=False)
        self._context_marker = self._encode(CONTEXT_MARKER)
        self._message_marker = self._encode(MESSAGE_MARKER)

    def encode(
        self, message: MessageText, rules: Sequence[RuleItem], *, with_context: bool = True
    ) -> EncodedMessage:
        """One input per rule item, all of the same message; `with_context=False` drops the parent.

        Raises:
            InputTooLongError: A rule item leaves no room for a message token.
        """
        target = self._encode(message.text)
        parent = self._parent_tail(message) if with_context else None
        item_ids = tuple(
            self._item(parent, target, self._encode(render_rule_item(rule))) for rule in rules
        )
        return EncodedMessage(item_ids=item_ids)

    def cuts(self, message: MessageText, rules: Sequence[RuleItem], *, flat: bool) -> InputCuts:
        """What `encode` (or `encode_flat`) cuts from `message` for any of the rule items.

        Raises:
            InputTooLongError: A rule item (or, for the flat input, the special tokens) leaves no
                room for a message token, as in `encode` and `encode_message_alone`.
        """
        target = self._encode(message.text)
        if flat:
            return InputCuts(message_cut=len(target) > self._flat_room(), parent_cut=False)
        parent = self._parent_tail(message)
        full_parent = len(self._encode(message.parent)) if message.parent is not None else 0
        message_cut = parent_cut = False
        for rule in rules:
            message_kept, parent_kept = self._kept(
                parent, target, self._encode(render_rule_item(rule))
            )
            message_cut |= message_kept < len(target)
            parent_cut |= full_parent > 0 and parent_kept < full_parent
        return InputCuts(message_cut=message_cut, parent_cut=parent_cut)

    def encode_message_alone(self, message: MessageText) -> tuple[int, ...]:
        """The input of the flat baseline: the message with the special tokens, cut from its end.

        Raises:
            InputTooLongError: The window holds only special tokens.
        """
        target = _truncated(self._encode(message.text), self._flat_room(), "right")
        return tuple(self._backend.post_process(target, None, True).ids)

    def encode_flat(self, message: MessageText, labels: MessageLabels | None) -> EncodedMessage:
        """The flat baseline's one-input message; its severity target is the primary rule's.

        `labels` are those of the cross-encoder (one per rule item), or `None` at inference.
        """
        return EncodedMessage(
            item_ids=(self.encode_message_alone(message),),
            labels=None if labels is None else labels.for_flat_baseline(),
        )

    def _flat_room(self) -> int:
        room = self._layout.max_length - self._single_specials
        if room < 1:
            message = f"max_length {self._layout.max_length} leaves no room for a token"
            raise InputTooLongError(message)
        return room

    def _item(self, parent: Encoding | None, target: Encoding, rule: Encoding) -> tuple[int, ...]:
        message_kept, parent_kept = self._kept(parent, target, rule)
        segments = [self._message_marker, _truncated(target, message_kept, "right")]
        if parent is not None and parent_kept > 0:
            segments = [self._context_marker, _truncated(parent, parent_kept, "left"), *segments]
        return tuple(self._backend.post_process(Encoding.merge(segments), rule, True).ids)

    def _kept(self, parent: Encoding | None, target: Encoding, rule: Encoding) -> tuple[int, int]:
        room = self._layout.max_length - self._pair_specials - len(rule) - len(self._message_marker)
        if room < 1:
            message = "the rule item leaves no room for a message token and is never cut"
            raise InputTooLongError(message)
        context_size = len(self._context_marker) + len(parent) if parent else 0
        message_kept = min(len(target), max(room - context_size, 1))
        parent_kept = min(
            len(parent) if parent else 0, room - message_kept - len(self._context_marker)
        )
        return message_kept, parent_kept

    def _parent_tail(self, message: MessageText) -> Encoding | None:
        if message.parent is None:
            return None
        return _truncated(self._encode(message.parent), self._layout.context_max_tokens, "left")

    def _encode(self, text: str) -> Encoding:
        return self._backend.encode(text, add_special_tokens=False)


def render_rule_item(rule: RuleItem) -> str:
    """The rule item as one text: its text, then its scope and exceptions with their markers."""
    fields = [rule.text]
    if rule.scope is not None:
        fields.append(RULE_SCOPE_MARKER + rule.scope)
    if rule.exceptions is not None:
        fields.append(RULE_EXCEPTIONS_MARKER + rule.exceptions)
    return RULE_FIELD_SEPARATOR.join(fields)


def _truncated(encoding: Encoding, keep: int, direction: str) -> Encoding:
    copy = Encoding.merge([encoding])
    if keep < len(copy):
        copy.truncate(keep, direction=direction)
    return copy
