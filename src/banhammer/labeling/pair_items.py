"""The pairs of the long pairs table as items to label: one per pair, with the text of the target.

Functional module: stateless frame transformations shared by the Stage-1 labelling and the pilot.
"""

import numpy as np
import polars as pl

from banhammer.labeling.constants import (
    FOLD_COLUMN,
    INVOCATION_COLUMN,
    LANGUAGE_COLUMN,
    MESSAGE_ID_COLUMN,
    PAIR_ID_COLUMN,
    PARENT_TEXT_COLUMN,
    ROLE_COLUMN,
    RULESET_ID_COLUMN,
    STRIPPED_SUFFIX,
    TEST_ROLE,
    TEXT_COLUMN,
)
from banhammer.labeling.errors import Stage1InputError

PAIR_COLUMNS = (
    PAIR_ID_COLUMN,
    RULESET_ID_COLUMN,
    MESSAGE_ID_COLUMN,
    LANGUAGE_COLUMN,
    PARENT_TEXT_COLUMN,
    FOLD_COLUMN,
)


def unique_pairs(pairs: pl.DataFrame) -> pl.DataFrame:
    """One row per pair, the row of its lowest fold, sorted by ruleset and then pair id.

    The pairs table is in long format, one row per (pair, fold) (D42), and a pair is labelled
    once (D17): the label does not depend on the fold. Sorting by ruleset keeps the prompt
    prefix of a ruleset together.

    Raises:
        Stage1InputError: A needed column is missing.
    """
    _require_columns(pairs, PAIR_COLUMNS, "pairs")
    return (
        pairs.select(PAIR_COLUMNS)
        .sort(FOLD_COLUMN, PAIR_ID_COLUMN)
        .unique(subset=PAIR_ID_COLUMN, keep="first", maintain_order=True)
        .sort(RULESET_ID_COLUMN, PAIR_ID_COLUMN)
    )


def evaluation_labels(labels: pl.DataFrame, pairs: pl.DataFrame) -> pl.DataFrame:
    """The rows of `labels` whose pair has a test row in `pairs`, in the order of `labels`.

    A pair of the enriched pool with no test row is training-only (D44): its message is never
    tested, so it is no evaluation item and the exports never draw it. Stage 1 still labels it.

    Raises:
        Stage1InputError: A needed column is missing.
    """
    _require_columns(pairs, (PAIR_ID_COLUMN, ROLE_COLUMN), "pairs")
    tested = pairs.filter(pl.col(ROLE_COLUMN) == TEST_ROLE).select(PAIR_ID_COLUMN).unique()
    return labels.join(tested, on=PAIR_ID_COLUMN, how="semi", maintain_order="left")


def with_message_text(pairs: pl.DataFrame, messages: pl.DataFrame) -> pl.DataFrame:
    """The pairs with the text of their target message, in the order of `pairs`.

    `messages` has the columns `message_id` and `text`, and may have `invocation` (the bot
    invocation cut off a kept command, see `with_stripped_commands`), which is carried along.

    Raises:
        Stage1InputError: A needed column is missing, or a pair's message is not in `messages`.
            The message gives a count, never an id or a text (H12).
    """
    _require_columns(messages, (MESSAGE_ID_COLUMN, TEXT_COLUMN), "messages")
    _require_columns(pairs, (PAIR_ID_COLUMN, MESSAGE_ID_COLUMN, PARENT_TEXT_COLUMN), "pairs")
    carried = [INVOCATION_COLUMN] if INVOCATION_COLUMN in messages.columns else []
    items = pairs.join(
        messages.select(MESSAGE_ID_COLUMN, TEXT_COLUMN, *carried),
        on=MESSAGE_ID_COLUMN,
        how="left",
        maintain_order="left",
    )
    missing = items[TEXT_COLUMN].null_count()
    if missing:
        message = f"{missing} pair(s) name a message that is not in the messages"
        raise Stage1InputError(message)
    return items


def with_stripped_commands(messages: pl.DataFrame, texts: pl.DataFrame) -> pl.DataFrame:
    """`messages`, with each kept bot command reduced to its text after the invocation.

    `messages` has `message_id` and `text`; `texts` is the output of the command filter
    (`CommandStore.read_texts`). The result adds the column `invocation`, what was cut off,
    null for a message that is not in `texts`. A message that is not in `texts` keeps its text,
    as does every other column. The order of `messages` is kept.

    Raises:
        Stage1InputError: A message of `texts` is not in `messages`. The message gives a count,
            never an id or a text (H12).
    """
    absent = texts.join(messages.select(MESSAGE_ID_COLUMN), on=MESSAGE_ID_COLUMN, how="anti")
    if absent.height:
        message = f"{absent.height} stripped text(s) name a message that is not in the messages"
        raise Stage1InputError(message)
    stripped_name = f"{TEXT_COLUMN}{STRIPPED_SUFFIX}"
    return (
        messages.join(
            texts,
            on=MESSAGE_ID_COLUMN,
            how="left",
            suffix=STRIPPED_SUFFIX,
            maintain_order="left",
        )
        .with_columns(pl.coalesce(stripped_name, TEXT_COLUMN).alias(TEXT_COLUMN))
        .drop(stripped_name)
    )


def seeded_subset(items: pl.DataFrame, limit: int | None, rng: np.random.Generator) -> pl.DataFrame:
    """`limit` rows of `items` drawn with `rng`, in their order; all of them if `limit` is None.

    The draw is a prefix of one permutation of the rows, so the same generator state and pool
    give the same rows, and a larger limit adds rows to a smaller one. A limit that is not
    below the number of rows gives all of them.
    """
    if limit is None or limit >= items.height:
        return items
    return items[np.sort(rng.permutation(items.height)[:limit])]


def _require_columns(frame: pl.DataFrame, columns: tuple[str, ...], label: str) -> None:
    absent = [column for column in columns if column not in frame.columns]
    if absent:
        message = f"{label} lack the column(s): {', '.join(absent)}"
        raise Stage1InputError(message)
