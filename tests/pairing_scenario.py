import datetime
from collections.abc import Iterable
from pathlib import Path

import polars as pl

from banhammer.messages import MessageStore
from banhammer.pairing import MessageExclusions, PairingInputs
from banhammer.rules import RULESETS_FILE_NAME
from message_frames import messages_frame, raw_frame

RULESETS = (
    ("en-1", "en", "discord"),
    ("en-2", "en", "discord"),
    ("en-3", "en", "reddit"),
    ("es-1", "es", "mastodon"),
    ("es-2", "es", "mastodon"),
    ("es-3", "es", "forum"),
)
FOLDS = 3
CHANNELS = 24
PER_CHANNEL = 5


def rulesets_frame() -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "ruleset_id": ruleset_id,
                "platform": platform,
                "language": language,
                "source_url": f"https://example.org/{ruleset_id}",
                "harvest_date": datetime.date(2026, 11, 1),
                "terms_note": "Public rule page.",
                "single_subject": None,
                "rule_count": 2,
            }
            for ruleset_id, language, platform in RULESETS
        ],
        schema_overrides={"single_subject": pl.String},
    )


def pool_rows() -> list[dict[str, object]]:
    """Messages in channels of one language; message 3 of each channel replies to message 2."""
    rows: list[dict[str, object]] = []
    for language in ("en", "es"):
        for channel in range(CHANNELS):
            for index in range(PER_CHANNEL):
                message_id = f"discord:{language}-{channel}-{index}"
                parent = f"discord:{language}-{channel}-{index - 1}" if index == 3 else None
                rows.append(
                    {
                        "message_id": message_id,
                        "channel_id": f"discord:{language}-ch{channel}",
                        "language": language,
                        "text": f"message {message_id}",
                        "parent_message_id": parent,
                        "context_source": "reply_link" if parent else "none",
                    }
                )
    return rows


def write_rules(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    rulesets_frame().write_parquet(directory / RULESETS_FILE_NAME)


def write_messages(directory: Path) -> None:
    store = MessageStore(directory)
    store.write_messages(messages_frame(pool_rows()))
    store.write_raw(raw_frame([{"message_id": row["message_id"]} for row in pool_rows()]))


POOL_COLUMNS = [
    "message_id",
    "channel_id",
    "parent_message_id",
    "text",
    "language",
    "dup_group_id",
]


def pairing_inputs() -> PairingInputs:
    rows = pool_rows()
    pool = pl.DataFrame(rows).with_columns(dup_group_id=pl.col("message_id")).select(POOL_COLUMNS)
    raw = raw_frame([{"message_id": row["message_id"]} for row in rows])
    return PairingInputs(rulesets_frame(), pool, raw.lazy())


def exclusions_for(inputs: PairingInputs, excluded: Iterable[str] = ()) -> MessageExclusions:
    """Flags that name every message of `inputs` and exclude the ids in `excluded`."""
    return MessageExclusions(
        judged_ids=frozenset(inputs.messages["message_id"]), excluded_ids=frozenset(excluded)
    )
