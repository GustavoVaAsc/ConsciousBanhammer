"""The token ids of the guard's template and answer, read from its tokenizer and checked."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from banhammer.models.constants import (
    ASSISTANT_ROLE,
    BEGIN_OF_TEXT_MARK,
    END_HEADER_MARK,
    END_OF_TURN_MARK,
    RESERVED_MARK_PATTERN,
    START_HEADER_MARK,
    USER_ROLE,
)
from banhammer.models.errors import GuardVocabularyError
from banhammer.models.guard_text import all_codes, next_rule_start, rule_line_start

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerFast


@dataclass(frozen=True)
class GuardVocabulary:
    """The ids the guard's input and answer are made of.

    `code_ids[4 * verdict + severity]` is the single token of the answer code of that cell, so one
    forward pass reads the whole (verdict, severity) distribution at one position; the codes of
    the invalid cells are there too, and the model's mass on them is the off-grid share of doc 6.2.
    `rule_number_ids[p]` is the single token of the number of the rule at position `p`, which
    follows `first_rule_lead_ids` (a line break and `R`) in an answer. `reserved_ids` are the
    chat-template tokens, which only the template may write.
    """

    begin_of_text: int
    start_header: int
    end_header: int
    end_of_turn: int
    user_ids: tuple[int, ...]
    assistant_ids: tuple[int, ...]
    code_ids: tuple[int, ...]
    rule_number_ids: tuple[int, ...]
    first_rule_lead_ids: tuple[int, ...]
    next_rule_lead_ids: tuple[int, ...]
    reserved_ids: frozenset[int]

    @property
    def pad_id(self) -> int:
        """The id padding rows are filled with; the mask hides it, so any known id would do."""
        return self.end_of_turn

    @classmethod
    def read(cls, tokenizer: "PreTrainedTokenizerFast", max_rules: int) -> "GuardVocabulary":
        """The vocabulary of `tokenizer`, with a single token for each code and rule number.

        Raises:
            GuardVocabularyError: A template token is missing, or a code or a rule number from 1
                to `max_rules` is not exactly one token, or two of them share a token.
        """
        vocab = tokenizer.get_vocab()

        def mark(text: str) -> int:
            token = vocab.get(text)
            if token is None:
                message = f"the tokenizer has no template token {text}"
                raise GuardVocabularyError(message)
            return int(token)

        def ids(text: str) -> tuple[int, ...]:
            return tuple(tokenizer.encode(text, add_special_tokens=False))

        reserved = {token for text, token in vocab.items() if re.match(RESERVED_MARK_PATTERN, text)}
        reserved.update(
            token for token in (tokenizer.bos_token_id, tokenizer.eos_token_id) if token is not None
        )
        return cls(
            begin_of_text=mark(BEGIN_OF_TEXT_MARK),
            start_header=mark(START_HEADER_MARK),
            end_header=mark(END_HEADER_MARK),
            end_of_turn=mark(END_OF_TURN_MARK),
            user_ids=ids(USER_ROLE),
            assistant_ids=ids(ASSISTANT_ROLE),
            code_ids=_single_tokens("answer code", all_codes(), ids),
            rule_number_ids=_single_tokens(
                "rule number", tuple(str(number) for number in range(1, max_rules + 1)), ids
            ),
            first_rule_lead_ids=ids(rule_line_start()),
            next_rule_lead_ids=ids(next_rule_start()),
            reserved_ids=frozenset(reserved),
        )


def _single_tokens(
    what: str, texts: tuple[str, ...], encode: Callable[[str], tuple[int, ...]]
) -> tuple[int, ...]:
    tokens: list[int] = []
    for text in texts:
        encoded = encode(text)
        if len(encoded) != 1:
            message = f"the {what} {text!r} is {len(encoded)} tokens, not one"
            raise GuardVocabularyError(message)
        tokens.append(encoded[0])
    if len(set(tokens)) != len(tokens):
        message = f"two {what}s share a token"
        raise GuardVocabularyError(message)
    return tuple(tokens)
