from collections.abc import Sequence
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.pairing import (
    PAIRING_SECTION,
    InvariantSettings,
    MessageExclusions,
    PairingArtifacts,
    PairingBuildSettings,
    PairingCounts,
    PairsManifest,
    ParentCounts,
    RulesetInfo,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
REPOSITORY_PAIRING: dict[str, Any] = yaml.safe_load(
    (REPO_ROOT / PARAMS_FILE_NAME).read_text(encoding="utf-8")
)[PAIRING_SECTION]
REPOSITORY_INVARIANT_SETTINGS = InvariantSettings.model_validate(REPOSITORY_PAIRING)
FOLDS = 3
PAIRS_PER_FOLD = 2
PAIRS_PER_RULESET = FOLDS * PAIRS_PER_FOLD
INVARIANT_SETTINGS = InvariantSettings.model_validate(
    REPOSITORY_PAIRING
    | {
        "output_dir": "out",
        "outer_folds": FOLDS,
        "messages_per_ruleset": PAIRS_PER_RULESET,
        "heldout_messages_per_ruleset": PAIRS_PER_FOLD,
        "fold_language_share_tolerance": 0.2,
    }
)


def build_settings(**overrides: object) -> PairingBuildSettings:
    values: dict[str, object] = {
        "output_dir": "out",
        "outer_folds": 2,
        "messages_per_ruleset": 60,
        "placement_tolerance": 0.1,
    }
    merged = values | overrides
    if "heldout_messages_per_ruleset" not in merged:
        merged["heldout_messages_per_ruleset"] = int(str(merged["messages_per_ruleset"])) // int(
            str(merged["outer_folds"])
        )
    return PairingBuildSettings.model_validate(merged)


def ruleset_info(
    ruleset_id: str, *, language: str = "en", platform: str = "discord"
) -> RulesetInfo:
    return RulesetInfo(ruleset_id=ruleset_id, language=language, platform=platform)


def rulesets_with_folds(rows: Sequence[tuple[str, str, int]]) -> pl.DataFrame:
    """Ruleset-fold frame from `(ruleset_id, language, fold)` triples."""
    return pl.DataFrame(
        [
            {
                "ruleset_id": ruleset_id,
                "language": language,
                "platform": "discord",
                "rule_count": 5,
                "fold": fold,
            }
            for ruleset_id, language, fold in rows
        ],
        schema={
            "ruleset_id": pl.String,
            "language": pl.String,
            "platform": pl.String,
            "rule_count": pl.Int64,
            "fold": pl.Int64,
        },
    )


def pool_messages(rows: Sequence[tuple[str, str, str, str]]) -> pl.DataFrame:
    """Channel-dealing input from `(message_id, channel_id, language, dup_group_id)`."""
    return pl.DataFrame(
        rows,
        schema={
            "message_id": pl.String,
            "channel_id": pl.String,
            "language": pl.String,
            "dup_group_id": pl.String,
        },
        orient="row",
    )


RULESET_ROWS = (
    ("en-a", "en", "discord", 1),
    ("en-b", "en", "discord", 2),
    ("en-c", "en", "reddit", 3),
    ("es-a", "es", "mastodon", 1),
    ("es-b", "es", "mastodon", 2),
    ("es-c", "es", "forum", 3),
)


def empty_parent_columns() -> list[pl.Expr]:
    return [
        pl.lit(None, dtype=pl.String).alias("parent_message_id"),
        pl.lit(None, dtype=pl.String).alias("parent_channel_id"),
        pl.lit(None, dtype=pl.String).alias("parent_text"),
        pl.lit("none").alias("context_source"),
    ]


def valid_manifest(pairs_per_ruleset: dict[str, int]) -> PairsManifest:
    settings = build_settings(outer_folds=FOLDS, messages_per_ruleset=PAIRS_PER_RULESET)
    counts = PairingCounts(
        rulesets_per_fold={1: 2, 2: 2, 3: 2},
        held_out={1: ("en-a", "es-a"), 2: ("en-b", "es-b"), 3: ("en-c", "es-c")},
        channels=len(pairs_per_ruleset),
        messages_per_fold={},
        left_out_group_cut={},
        left_out_command_only={},
        test_pairs_per_fold={},
        train_pairs_per_fold={},
        pairs_per_ruleset=pairs_per_ruleset,
        parents=ParentCounts(
            messages=0,
            linked=0,
            from_pool=0,
            from_raw=0,
            missing=0,
            blank=0,
            other_channel=0,
            group_cut=0,
            twin_in_other_fold=0,
            unassigned=0,
        ),
    )
    return PairsManifest(seed=0, settings=settings, counts=counts)


def role_rows(
    ruleset_id: str, message_id: str, language: str, ruleset_fold: int, message_fold: int
) -> list[dict[str, object]]:
    """The rows of one pair: its test row in the fold of its message, then its training rows."""
    rows: list[dict[str, object]] = []
    for fold in range(1, FOLDS + 1):
        if fold == message_fold:
            role, heldout = "test", ruleset_fold == fold
        elif fold != ruleset_fold:
            role, heldout = "train", False
        else:
            continue
        rows.append(
            {
                "pair_id": f"{ruleset_id}|{message_id}",
                "ruleset_id": ruleset_id,
                "message_id": message_id,
                "language": language,
                "fold": fold,
                "role": role,
                "ruleset_heldout": heldout,
            }
        )
    return rows


def valid_artifacts() -> PairingArtifacts:
    """Three folds, a Spanish and an English ruleset held out in each, every pair in its folds.

    Each fold's channels hold two messages of each language; every ruleset is paired with the
    messages of its language in all three folds, so six pairs a ruleset.
    """
    ruleset_partitions = pl.DataFrame(
        [
            {
                "ruleset_id": ruleset_id,
                "language": language,
                "platform": platform,
                "rule_count": 5,
                "fold": fold,
            }
            for ruleset_id, language, platform, fold in RULESET_ROWS
        ]
    )
    messages = [
        {
            "message_id": f"{language}-{fold}-m{index}",
            "channel_id": f"ch-{language}-{fold}",
            "language": language,
            "dup_group_id": f"{language}-{fold}-m{index}",
            "fold": fold,
            "left_out_reason": None,
        }
        for language in ("en", "es")
        for fold in range(1, FOLDS + 1)
        for index in range(PAIRS_PER_FOLD)
    ]
    message_partitions = pl.DataFrame(messages, schema_overrides={"left_out_reason": pl.String})
    rows = [
        row
        for ruleset_id, language, _, ruleset_fold in RULESET_ROWS
        for message in messages
        if message["language"] == language
        for row in role_rows(
            ruleset_id,
            str(message["message_id"]),
            language,
            ruleset_fold,
            int(str(message["fold"])),
        )
    ]
    pairs = pl.DataFrame(rows).with_columns(*empty_parent_columns())
    return PairingArtifacts(
        pairs=pairs,
        ruleset_partitions=ruleset_partitions,
        message_partitions=message_partitions,
        messages=message_partitions.select("message_id", "channel_id", "dup_group_id", "language"),
        rulesets=ruleset_partitions.drop("fold"),
        manifest=valid_manifest({row[0]: PAIRS_PER_RULESET for row in RULESET_ROWS}),
        exclusions=MessageExclusions(
            judged_ids=frozenset(message_partitions["message_id"]), excluded_ids=frozenset()
        ),
    )
