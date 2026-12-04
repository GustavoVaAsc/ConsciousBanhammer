"""The texts of the enriched pool as the labelling stages read them (D44)."""

import polars as pl

from banhammer.labeling.command_store import CommandStore
from banhammer.labeling.constants import MESSAGE_ID_COLUMN, TEXT_COLUMN
from banhammer.labeling.errors import Stage1InputError
from banhammer.labeling.pair_items import with_stripped_commands
from banhammer.messages import MessageStore

MESSAGE_COLUMNS = (MESSAGE_ID_COLUMN, TEXT_COLUMN)


class PoolMessages:
    """Reads the messages of the enriched pool, each kept bot command cut to its text (D39).

    The stripped texts of the kept commands are in two files, one for each filtered stratum:
    `messages_commands` wrote those of the frozen pool and `enrichment_commands` those of the
    mined messages. External messages are not filtered and have none. The frozen messages are the
    start of the enriched pool, so a frozen text whose message is absent is an error. The mined
    filter ran on every mined message and the build keeps only some of them (the language filter
    drops others), so the texts of the mined messages that are not in the pool are left out.
    """

    def __init__(
        self, messages: MessageStore, frozen_commands: CommandStore, mined_commands: CommandStore
    ) -> None:
        """Read the pool from `messages` and the stripped texts from the two command stores."""
        self._messages = messages
        self._frozen_commands = frozen_commands
        self._mined_commands = mined_commands

    def read(self) -> pl.DataFrame:
        """The pool's `message_id` and `text`, and `invocation` (null where nothing was cut).

        Raises:
            Stage1InputError: A frozen stripped text names a message that is not in the pool, or
                a message has a stripped text in both files. The message gives counts, never an
                id or a text (H12).
        """
        pool = self._messages.read_messages().select(MESSAGE_COLUMNS).collect()
        frozen = self._frozen_commands.read_texts()
        mined = self._mined_commands.read_texts().join(
            pool.select(MESSAGE_ID_COLUMN), on=MESSAGE_ID_COLUMN, how="semi"
        )
        repeated = frozen.join(mined.select(MESSAGE_ID_COLUMN), on=MESSAGE_ID_COLUMN, how="semi")
        if repeated.height:
            message = (
                f"{repeated.height} message(s) have a stripped text in both the frozen and "
                "the mined command files"
            )
            raise Stage1InputError(message)
        return with_stripped_commands(pool, pl.concat([frozen, mined]))
