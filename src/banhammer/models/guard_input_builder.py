"""The token ids of the guard's prompt and answer, and what happens when they do not fit."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from banhammer.core.template_escape import escaped_json
from banhammer.models.constants import (
    FIELD_END,
    MESSAGE_MARKER,
    PARENT_FIELD,
    SEVERITY_COUNT,
)
from banhammer.models.errors import GuardInputTooLongError, GuardTemplateInjectionError
from banhammer.models.guard_text import head_text, tail_text
from banhammer.models.guard_vocabulary import GuardVocabulary
from banhammer.models.training_records import RulesetDefinition, TrainingExample

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerFast


@dataclass(frozen=True)
class GuardPrompt:
    """The ids of one prompt, up to the start of the answer, and what was cut to fit.

    `parent_shortened` is true when the parent kept fewer characters than it has (the tail budget
    or the window), `parent_dropped` when none of it fit, and `message_truncated` when the message
    lost its end.
    """

    ids: tuple[int, ...]
    message_truncated: bool
    parent_shortened: bool
    parent_dropped: bool

    @property
    def parent_cut(self) -> bool:
        """Whether any of the parent was lost, shortened or dropped."""
        return self.parent_shortened or self.parent_dropped


@dataclass(frozen=True)
class _Fitted:
    """A field as ids, label and end included, and whether its text lost characters."""

    ids: tuple[int, ...]
    kept: int
    cut: bool


class GuardInputBuilder:
    """Turns an example into the ids of a Llama Guard 3 prompt and of its answer.

    The prompt is the user turn (`guard_text`: task, rules, conversation, instruction) and the
    opening of the assistant turn, so the next token is the first token of the answer. The
    template tokens are written by id; every other piece (the rules, the parent, the message) is
    encoded on its own and refused if it contains a reserved chat-template token, which the
    escaping of the message makes impossible and a curated rule text should never do. Pieces are
    encoded separately, so a prompt tokenizes the same at training and at scoring time.

    Fitting the window (`max_length`, the answer included), as the cross-encoder does: the rules
    are never cut. The parent keeps its last `context_max_tokens` tokens; the message loses its
    end when it is still over the window, whatever the role of the row, so a row trains, validates
    and is scored on the same kind of cut; only when the message would keep nothing does the
    parent give up more, and it is dropped if nothing of it fits. The raw text is cut first and
    escaped after, re-encoding until it fits, so a cut field is always a whole JSON string with
    its closing quote.
    """

    def __init__(
        self,
        tokenizer: "PreTrainedTokenizerFast",
        vocabulary: GuardVocabulary,
        max_length: int,
        context_max_tokens: int,
    ) -> None:
        """Take the tokenizer, its vocabulary, the window and the longest parent tail."""
        self._tokenizer = tokenizer
        self._vocabulary = vocabulary
        self._max_length = max_length
        self._context_max_tokens = context_max_tokens
        self._heads: dict[str, tuple[int, ...]] = {}
        self._tail = self._build_tail()

    @property
    def vocabulary(self) -> GuardVocabulary:
        """The ids the prompts and answers are made of."""
        return self._vocabulary

    @property
    def scoring_reserve(self) -> int:
        """The tokens a scored prompt may still grow by: the code and the lead of the rule line."""
        return 1 + len(self._vocabulary.first_rule_lead_ids)

    def answer(self, example: TrainingExample, ruleset: RulesetDefinition) -> tuple[int, ...]:
        """The ids of the answer to `example`: its code, the cited rules and the end of the turn.

        Raises:
            GuardVocabularyError: A cited rule has a position the vocabulary has no number for.
        """
        vocabulary = self._vocabulary
        ids = [vocabulary.code_ids[example.verdict.ordinal * SEVERITY_COUNT + example.severity]]
        for position, rule_id in enumerate(example.rule_ids):
            lead = (
                vocabulary.first_rule_lead_ids if position == 0 else vocabulary.next_rule_lead_ids
            )
            ids.extend(lead)
            ids.append(vocabulary.rule_number_ids[ruleset.rule_ids.index(rule_id)])
        ids.append(vocabulary.end_of_turn)
        return tuple(ids)

    def prompt(
        self,
        example: TrainingExample,
        ruleset: RulesetDefinition,
        *,
        with_context: bool,
        reserve: int,
    ) -> GuardPrompt:
        """The prompt of `example`, leaving `reserve` tokens of the window for what follows it.

        Raises:
            GuardInputTooLongError: The rules leave no room for a single message character.
            GuardTemplateInjectionError: A piece of text encodes to a reserved token.
        """
        head = self._head(ruleset)
        message_text = example.message.text
        parent_text = example.message.parent if with_context else None
        room = self._max_length - reserve - len(head) - len(self._tail)
        parent, message = self._fit_both(parent_text, message_text, room)
        if message.kept < 1:
            text = f"{ruleset.ruleset_id}: the rules leave no room for a message token"
            raise GuardInputTooLongError(text)
        ids = (*head, *(parent.ids if parent else ()), *message.ids, *self._tail)
        return GuardPrompt(
            ids,
            message_truncated=message.cut,
            parent_shortened=parent is not None and parent.kept > 0 and parent.cut,
            parent_dropped=parent_text is not None and (parent is None or parent.kept < 1),
        )

    def _fit_both(
        self, parent_text: str | None, message_text: str, room: int
    ) -> tuple[_Fitted | None, _Fitted]:
        """The parent (or `None`) and the message in `room` tokens, the parent giving way first."""
        message_label = self._payload(MESSAGE_MARKER)
        end = self._payload(FIELD_END)
        message_overhead = len(message_label) + len(end)
        parent = None
        if parent_text is not None:
            parent = self._fit_parent(parent_text, room - message_overhead)
        taken = len(parent.ids) if parent else 0
        message = self._fit_field(
            message_label, message_text, room - taken - message_overhead, keep_end=False
        )
        if message.kept < 1 and parent is not None:
            parent = None
            message = self._fit_field(
                message_label, message_text, room - message_overhead, keep_end=False
            )
        return parent, message

    def _fit_parent(self, text: str, room: int) -> _Fitted | None:
        label = self._payload(PARENT_FIELD)
        end = self._payload(FIELD_END)
        budget = min(self._context_max_tokens, room - len(label) - len(end) - 1)
        fitted = self._fit_field(label, text, budget, keep_end=True)
        return fitted if fitted.kept > 0 else None

    def _fit_field(
        self, label: tuple[int, ...], text: str, budget: int, *, keep_end: bool
    ) -> _Fitted:
        """`label`, the longest start (or end) of `text` whose escaped ids fit `budget`, the end.

        The body is the escaped JSON of the kept characters, so its quotes always close. `kept` is
        0 when not even an empty string fits.
        """
        body, kept = self._fit_text(text, budget, keep_end=keep_end)
        end = self._payload(FIELD_END)
        return _Fitted((*label, *body, *end), kept, kept < len(text))

    def _fit_text(self, text: str, budget: int, *, keep_end: bool) -> tuple[tuple[int, ...], int]:
        full = self._payload(escaped_json(text))
        if len(full) <= budget:
            return full, len(text)
        low, high = 0, len(text)
        while low < high:
            middle = (low + high + 1) // 2
            if len(self._payload(escaped_json(_piece(text, middle, keep_end=keep_end)))) <= budget:
                low = middle
            else:
                high = middle - 1
        return self._payload(escaped_json(_piece(text, low, keep_end=keep_end))), low

    def _head(self, ruleset: RulesetDefinition) -> tuple[int, ...]:
        if ruleset.ruleset_id not in self._heads:
            vocabulary = self._vocabulary
            self._heads[ruleset.ruleset_id] = (
                vocabulary.begin_of_text,
                vocabulary.start_header,
                *vocabulary.user_ids,
                vocabulary.end_header,
                *self._payload(head_text(ruleset)),
            )
        return self._heads[ruleset.ruleset_id]

    def _build_tail(self) -> tuple[int, ...]:
        vocabulary = self._vocabulary
        return (
            *self._payload(tail_text()),
            vocabulary.end_of_turn,
            vocabulary.start_header,
            *vocabulary.assistant_ids,
            vocabulary.end_header,
            *self._payload(FIELD_END),
        )

    def _payload(self, text: str) -> tuple[int, ...]:
        ids = tuple(self._tokenizer.encode(text, add_special_tokens=False))
        if self._vocabulary.reserved_ids.intersection(ids):
            message = "a piece of the prompt encodes to a reserved chat-template token"
            raise GuardTemplateInjectionError(message)
        return ids


def _piece(text: str, count: int, *, keep_end: bool) -> str:
    return text[len(text) - count :] if keep_end else text[:count]
