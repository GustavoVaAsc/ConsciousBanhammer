"""The artifacts the split invariants read, with the S1 and S2 sources they are checked against."""

from dataclasses import dataclass

import polars as pl

from banhammer.pairing.constants import Column
from banhammer.pairing.exclusions import MessageExclusions
from banhammer.pairing.manifest import PairsManifest
from banhammer.pairing.sources import PairingSources
from banhammer.pairing.store import PairingStore

SOURCE_CHANNEL = "source_channel"
SOURCE_GROUP = "source_group"
SOURCE_LANGUAGE = "source_language"
RULESET_LANGUAGE = "ruleset_language"
RULESET_PARTITION = "ruleset_partition"
MESSAGE_PARTITION = "message_partition"
MESSAGE_REASON = "message_reason"


@dataclass(frozen=True)
class PairingArtifacts:
    """The pairing outputs and the S1 and S2 tables they must agree with.

    `messages` holds `message_id`, `channel_id`, `dup_group_id` and `language` as the messages
    boundary has them, and `rulesets` and `clusters` are the S1 tables. `exclusions` are the
    messages the command filter classed `command_only`, as its flags name them. The invariants read
    channels, duplicate groups and languages from these sources, never from the copies the
    pairing tables carry, which a check compares with them.
    """

    pairs: pl.DataFrame
    ruleset_partitions: pl.DataFrame
    message_partitions: pl.DataFrame
    messages: pl.DataFrame
    rulesets: pl.DataFrame
    clusters: pl.DataFrame
    manifest: PairsManifest
    exclusions: MessageExclusions

    @classmethod
    def load(
        cls, store: PairingStore, sources: PairingSources, exclusions: MessageExclusions
    ) -> "PairingArtifacts":
        """Read every artifact, each validated against its schema, and keep `exclusions`.

        Raises:
            ArtifactError: A file is missing or unreadable.
            MessageSchemaError: A file breaks its schema.
        """
        return cls(
            pairs=store.read_pairs(),
            ruleset_partitions=store.read_ruleset_partitions(),
            message_partitions=store.read_message_partitions(),
            messages=sources.message_columns(),
            rulesets=sources.rulesets(),
            clusters=sources.clusters(),
            manifest=store.read_manifest(),
            exclusions=exclusions,
        )

    def pairs_with_sources(self) -> pl.DataFrame:
        """The pairs with the channel, duplicate group and language of their source message."""
        return self.pairs.join(
            self.messages.select(
                Column.MESSAGE_ID,
                pl.col(Column.CHANNEL_ID).alias(SOURCE_CHANNEL),
                pl.col(Column.DUP_GROUP_ID).alias(SOURCE_GROUP),
                pl.col(Column.LANGUAGE).alias(SOURCE_LANGUAGE),
            ),
            on=Column.MESSAGE_ID,
        ).join(
            self.rulesets.select(
                Column.RULESET_ID, pl.col(Column.LANGUAGE).alias(RULESET_LANGUAGE)
            ),
            on=Column.RULESET_ID,
        )

    def pairs_with_partitions(self) -> pl.DataFrame:
        """The pairs with the partition of their ruleset and of their message."""
        rulesets = self.ruleset_partitions.select(
            Column.RULESET_ID, pl.col(Column.PARTITION).alias(RULESET_PARTITION)
        )
        messages = self.message_partitions.select(
            Column.MESSAGE_ID, pl.col(Column.PARTITION).alias(MESSAGE_PARTITION)
        )
        return self.pairs.join(rulesets, on=Column.RULESET_ID).join(messages, on=Column.MESSAGE_ID)

    def assigned_source_messages(self) -> pl.DataFrame:
        """The source messages that have a partition, with it and with nothing of the copies."""
        return self.messages.join(
            self.message_partitions.select(Column.MESSAGE_ID, Column.PARTITION),
            on=Column.MESSAGE_ID,
        ).filter(pl.col(Column.PARTITION).is_not_null())
