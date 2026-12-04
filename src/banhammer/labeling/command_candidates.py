"""The candidate rule of the command filter: which messages are worth asking the judge about."""

import re

import polars as pl

from banhammer.labeling.constants import (
    COMMAND_WORD_TAIL,
    IS_CANDIDATE_COLUMN,
    LETTER_PATTERN,
    LETTER_PREFIX_BODY,
    SYMBOL_PREFIX_BODY,
    TEXT_COLUMN,
    WORD_PREFIX_BODY,
)
from banhammer.labeling.settings import LabelingSettings


class CandidateRule:
    """Marks the messages that look like a bot invocation, judged on the text after whitespace.

    A message is a candidate when it starts with one of three shapes, by this rule alone and
    before any judge call:

    - a symbol of `labeling.command_prefixes` and then a letter (`!play x`, `-p x`);
    - 1 to `labeling.letter_prefix_max_letters` ASCII letters, a symbol of
      `labeling.letter_prefix_symbols` and, with no space between, a letter or digit, in any
      case (`m!play`, `P!catch`; not `ok! `, `ya!` or `no! jaja`);
    - a word of `labeling.word_prefixes`, a space and a letter, in any case (`pls meme`).

    The last two are Discord bots whose prefix has letters (Jockie Music, Pokétwo, Dank Memer,
    OwO). Each is a loose net; the judge decides.
    """

    def __init__(self, settings: LabelingSettings) -> None:
        """Take the `labeling` settings that define the three shapes."""
        self._prefixes = list(settings.command_prefixes)
        prefix_symbols = "".join(re.escape(prefix) for prefix in self._prefixes)
        self._symbol_prefix = SYMBOL_PREFIX_BODY.format(symbols=prefix_symbols)
        symbols = "".join(re.escape(symbol) for symbol in settings.letter_prefix_symbols)
        self._letter_prefix = LETTER_PREFIX_BODY.format(
            max_letters=settings.letter_prefix_max_letters, symbols=symbols
        )
        words = "|".join(re.escape(word) for word in settings.word_prefixes)
        self._word_prefix = WORD_PREFIX_BODY.format(words=words)

    def invocation_pattern(self) -> str:
        """A regex for the bot invocation a candidate starts with: its prefix and command word.

        It is the three shapes of the class docstring, each followed by the rest of the word
        (`!play`, `m!play`, `pls meme`), and is meant to be anchored at the start of the
        whitespace-stripped text.
        """
        shapes = (self._symbol_prefix, self._letter_prefix, self._word_prefix)
        return "|".join(f"(?:{shape}{COMMAND_WORD_TAIL})" for shape in shapes)

    def expression(self) -> pl.Expr:
        """A Polars expression over `text`: true for a candidate, named `is_candidate`."""
        stripped = pl.col(TEXT_COLUMN).str.strip_chars()
        starts_with_prefix = stripped.str.slice(0, 1).is_in(self._prefixes)
        then_a_letter = stripped.str.slice(1, 1).str.contains(LETTER_PATTERN)
        letters_then_symbol = stripped.str.contains(f"^{self._letter_prefix}")
        word_then_letter = stripped.str.contains(f"^{self._word_prefix}")
        return (
            (starts_with_prefix & then_a_letter) | letters_then_symbol | word_then_letter
        ).alias(IS_CANDIDATE_COLUMN)
