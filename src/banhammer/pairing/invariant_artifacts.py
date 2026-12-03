"""The artifacts the split invariants read, with the S1 and S2 sources they are checked against."""

from dataclasses import dataclass

import polars as pl

from banhammer.pairing.constants import MESSAGE_FOLD, RULESET_FOLD, Column, Role
from banhammer.pairing.exclusions import MessageExclusions
from banhammer.pairing.manifest import PairsManifest
from banhammer.pairing.sources import PairingSources
from banhammer.pairing.store import PairingStore

SOURCE_CHANNEL = "source_channel"
SOURCE_GROUP = "source_group"
SOURCE_LANGUAGE = "source_language"
RULESET_LANGUAGE = "ruleset_language"


@dataclass(frozen=True)
class PairingArtifacts:
    """The pairing outputs and the S1 and S2 tables they must agree with.

    `messages` holds `message_id`, `channel_id`, `dup_group_id` and `language` as the messages
    boundary has them, and `rulesets` is the S1 rulesets table. `exclusions` are the messages the
    command filter classed `command_only`, as its flags name them. The invariants read channels,
    duplicate groups and languages from these sources, never from the copies the pairing tables
    carry, which a check compares with them.
    """

    pairs: pl.DataFrame
    ruleset_partitions: pl.DataFrame
    message_partitions: pl.DataFrame
    messages: pl.DataFrame
    rulesets: pl.DataFrame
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
            manifest=store.read_manifest(),
            exclusions=exclusions,
        )

    def test_pairs(self) -> pl.DataFrame:
        """The test rows of the pairs: each pair appears there once, in the fold of its message."""
        return self.pairs.filter(pl.col(Column.ROLE) == Role.TEST.value)

    def train_pairs(self) -> pl.DataFrame:
        """The training rows of the pairs."""
        return self.pairs.filter(pl.col(Column.ROLE) == Role.TRAIN.value)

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

    def pairs_with_folds(self) -> pl.DataFrame:
        """The pairs with the fold that holds their ruleset out and the fold of their message."""
        return self.pairs.join(self.ruleset_folds(), on=Column.RULESET_ID).join(
            self.message_folds(), on=Column.MESSAGE_ID
        )

    def ruleset_folds(self) -> pl.DataFrame:
        """Each ruleset with the fold that holds it out, as `ruleset_fold`."""
        return self.ruleset_partitions.select(
            Column.RULESET_ID, pl.col(Column.FOLD).alias(RULESET_FOLD)
        )

    def message_folds(self) -> pl.DataFrame:
        """Each message with the fold of its channel, as `message_fold`; null when left out."""
        return self.message_partitions.select(
            Column.MESSAGE_ID, pl.col(Column.FOLD).alias(MESSAGE_FOLD)
        )

    def assigned_source_messages(self) -> pl.DataFrame:
        """The source messages that have a fold, with it and with nothing of the copies."""
        return self.messages.join(
            self.message_partitions.select(Column.MESSAGE_ID, Column.FOLD), on=Column.MESSAGE_ID
        ).filter(pl.col(Column.FOLD).is_not_null())
