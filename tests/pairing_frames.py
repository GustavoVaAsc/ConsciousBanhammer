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
INVARIANT_SETTINGS = InvariantSettings.model_validate(
    REPOSITORY_PAIRING
    | {
        "output_dir": "out",
        "n_folds": 2,
        "holdout": {"en": 1, "es": 1},
        "messages_per_ruleset": 2,
    }
)


def build_settings(**overrides: object) -> PairingBuildSettings:
    values: dict[str, object] = {
        "output_dir": "out",
        "n_folds": 2,
        "holdout": {"en": 1, "es": 1},
        "holdout_pinned": [],
        "messages_per_ruleset": 3,
        "repair_max_tries": 5,
        "placement_tolerance": 0.1,
    }
    return PairingBuildSettings.model_validate(values | overrides)


def ruleset_info(
    ruleset_id: str,
    *,
    language: str = "en",
    platform: str = "discord",
    rule_count: int = 5,
    clusters: Sequence[str] = (),
) -> RulesetInfo:
    return RulesetInfo(
        ruleset_id=ruleset_id,
        language=language,
        platform=platform,
        rule_count=rule_count,
        cluster_ids=frozenset(clusters or (f"c-{ruleset_id}",)),
    )


def rulesets_with_partitions(rows: Sequence[tuple[str, str, str]]) -> pl.DataFrame:
    """Ruleset-partition frame from `(ruleset_id, language, partition)` triples."""
    return pl.DataFrame(
        [
            {
                "ruleset_id": ruleset_id,
                "language": language,
                "platform": "discord",
                "rule_count": 5,
                "partition": partition,
            }
            for ruleset_id, language, partition in rows
        ],
        schema={
            "ruleset_id": pl.String,
            "language": pl.String,
            "platform": pl.String,
            "rule_count": pl.Int64,
            "partition": pl.String,
        },
    )


def pool_messages(rows: Sequence[tuple[str, str, str, str]]) -> pl.DataFrame:
    """Message-partitioning input from `(message_id, channel_id, language, dup_group_id)`."""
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
    ("en-test", "en", "discord", "test", ("c-shared", "c-new-en")),
    ("en-a", "en", "discord", "fold_1", ("c-shared",)),
    ("es-test", "es", "mastodon", "test", ("c-new-es",)),
    ("es-a", "es", "mastodon", "fold_1", ("c-other",)),
    ("es-b", "es", "mastodon", "fold_2", ("c-other",)),
    ("en-b", "en", "discord", "fold_2", ("c-shared",)),
)
PAIRS_PER_RULESET = 2


def empty_parent_columns() -> list[pl.Expr]:
    return [
        pl.lit(None, dtype=pl.String).alias("parent_message_id"),
        pl.lit(None, dtype=pl.String).alias("parent_channel_id"),
        pl.lit(None, dtype=pl.String).alias("parent_text"),
        pl.lit("none").alias("context_source"),
    ]


def valid_manifest(pairs_per_ruleset: dict[str, int]) -> PairsManifest:
    settings = build_settings(messages_per_ruleset=PAIRS_PER_RULESET)
    counts = PairingCounts(
        rulesets_per_partition={"fold_1": 2, "fold_2": 2, "test": 2},
        held_out=("en-test", "es-test"),
        holdout_swaps=0,
        holdout_without_new_cluster=(),
        channels=len(pairs_per_ruleset),
        messages_per_partition={},
        left_out_no_ruleset={},
        left_out_group_cut={},
        left_out_command_only={},
        pairs_per_partition={},
        pairs_per_ruleset=pairs_per_ruleset,
        pair_shortfall={},
        parents=ParentCounts(
            messages=0,
            linked=0,
            from_pool=0,
            from_raw=0,
            missing=0,
            blank=0,
            other_channel=0,
            group_cut=0,
            unassigned=0,
        ),
    )
    return PairsManifest(seed=0, settings=settings, counts=counts)


def valid_artifacts() -> PairingArtifacts:
    """A small, consistent set of artifacts that breaks no invariant."""
    ruleset_partitions = pl.DataFrame(
        [
            {
                "ruleset_id": ruleset_id,
                "language": language,
                "platform": platform,
                "rule_count": 5,
                "partition": partition,
            }
            for ruleset_id, language, platform, partition, _ in RULESET_ROWS
        ]
    )
    messages = [
        {
            "message_id": f"{ruleset_id}-m{index}",
            "channel_id": f"ch-{ruleset_id}",
            "language": language,
            "dup_group_id": f"{ruleset_id}-m{index}",
            "partition": partition,
            "left_out_reason": None,
        }
        for ruleset_id, language, _, partition, _ in RULESET_ROWS
        for index in range(PAIRS_PER_RULESET)
    ]
    message_partitions = pl.DataFrame(messages, schema_overrides={"left_out_reason": pl.String})
    ruleset_id = pl.col("message_id").str.replace(r"-m\d+$", "")
    pairs = message_partitions.select(
        (ruleset_id + "|" + pl.col("message_id")).alias("pair_id"),
        ruleset_id.alias("ruleset_id"),
        "message_id",
        "language",
        "partition",
        *empty_parent_columns(),
    )
    clusters = pl.DataFrame(
        [
            {"ruleset_id": ruleset_id, "cluster_id": cluster_id}
            for ruleset_id, _, _, _, cluster_ids in RULESET_ROWS
            for cluster_id in cluster_ids
        ]
    )
    return PairingArtifacts(
        pairs=pairs,
        ruleset_partitions=ruleset_partitions,
        message_partitions=message_partitions,
        messages=message_partitions.select("message_id", "channel_id", "dup_group_id", "language"),
        rulesets=ruleset_partitions,
        clusters=clusters,
        manifest=valid_manifest({row[0]: PAIRS_PER_RULESET for row in RULESET_ROWS}),
        exclusions=MessageExclusions(
            judged_ids=frozenset(message_partitions["message_id"]), excluded_ids=frozenset()
        ),
    )
