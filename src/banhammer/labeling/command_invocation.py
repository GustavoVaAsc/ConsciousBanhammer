"""Removes the bot invocation from the messages the command filter keeps for their content."""

from dataclasses import dataclass

import polars as pl

from banhammer.labeling.command_candidates import CandidateRule
from banhammer.labeling.constants import (
    COMMAND_CLASS_COLUMN,
    INVOCATION_COLUMN,
    MESSAGE_ID_COLUMN,
    TEXT_COLUMN,
    CommandClass,
)

REMAINDER_COLUMN = "remainder"


@dataclass(frozen=True)
class StrippedCommands:
    """The settled flags and the texts left after the invocation of each kept command.

    `texts` has `message_id`, `text` and `invocation` (what was cut off), one row per
    `command_with_content` message that still has text once the invocation is gone. `emptied`
    counts the messages that had none and became `command_only`.
    """

    flags: pl.DataFrame
    texts: pl.DataFrame
    emptied: int


class InvocationStripper:
    """Cuts the prefix and the command word off the start of a `command_with_content` message.

    D39 keeps these messages because the text after the command is human-written, and labelling
    and training should see only that text. The remainder is the text with its edges trimmed:
    spaces inside it, mentions and links stay as they are. The command word is the letters,
    digits, `_` and `-` right after the prefix, so text glued to it (`!rep@x`, `.t,hola`) stays
    in the remainder. A message whose remainder is empty holds no human text, so its class
    becomes `command_only`; its answer source stays the judge's.
    """

    def __init__(self, rule: CandidateRule) -> None:
        """Take the candidate rule that defines what an invocation looks like."""
        self._pattern = f"^(?:{rule.invocation_pattern()})"

    def invocation(self) -> pl.Expr:
        """A Polars expression over `text`: the prefix and command word, null when there is none."""
        return (
            pl.col(TEXT_COLUMN)
            .str.strip_chars()
            .str.extract(f"({self._pattern})", 1)
            .alias(INVOCATION_COLUMN)
        )

    def remainder(self) -> pl.Expr:
        """A Polars expression over `text`: the text without its invocation, edges trimmed."""
        return (
            pl.col(TEXT_COLUMN)
            .str.strip_chars()
            .str.replace(self._pattern, "")
            .str.strip_chars()
            .alias(REMAINDER_COLUMN)
        )

    def strip(self, messages: pl.DataFrame, flags: pl.DataFrame) -> StrippedCommands:
        """Settle `flags` against the text of `messages` (columns `message_id` and `text`).

        Every flagged message must be in `messages`.
        """
        joined = flags.join(
            messages.select(MESSAGE_ID_COLUMN, TEXT_COLUMN),
            on=MESSAGE_ID_COLUMN,
            how="left",
            maintain_order="left",
        ).with_columns(self.remainder(), self.invocation())
        kept = pl.col(COMMAND_CLASS_COLUMN) == CommandClass.COMMAND_WITH_CONTENT.value
        emptied = kept & (pl.col(REMAINDER_COLUMN).str.len_chars() == 0)
        settled = joined.with_columns(
            pl.when(emptied)
            .then(pl.lit(CommandClass.COMMAND_ONLY.value))
            .otherwise(pl.col(COMMAND_CLASS_COLUMN))
            .alias(COMMAND_CLASS_COLUMN)
        ).select(flags.columns)
        texts = joined.filter(kept & ~emptied).select(
            MESSAGE_ID_COLUMN, pl.col(REMAINDER_COLUMN).alias(TEXT_COLUMN), INVOCATION_COLUMN
        )
        return StrippedCommands(
            flags=settled, texts=texts, emptied=int(joined.select(emptied.sum()).item())
        )
