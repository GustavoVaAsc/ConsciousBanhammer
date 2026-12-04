"""Which raw messages the pool and the mining may draw from: non-blank messages by humans.

Functional module: stateless expressions shared by the pool builder and the mining stage, so
both see the same population (a missing bot flag counts as human).
"""

import polars as pl

from banhammer.messages.constants import Column


def is_blank() -> pl.Expr:
    """True for a message whose text is empty or whitespace."""
    return pl.col(Column.TEXT).str.strip_chars() == ""


def is_bot() -> pl.Expr:
    """True for a message sent by a bot; a missing flag counts as human."""
    return pl.col(Column.IS_BOT).fill_null(value=False)


def human_messages(raw: pl.LazyFrame) -> pl.LazyFrame:
    """The non-blank messages of `raw` that no bot sent."""
    return raw.filter(~is_blank() & ~is_bot())
