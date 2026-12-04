from pathlib import Path

import polars as pl

from banhammer.messages import EnrichmentPoolCounts, MinorSexualGuard
from banhammer.pairing import (
    EnrichmentBuild,
    EnrichmentBuilder,
    EnrichmentBuildSettings,
    EnrichmentExclusions,
    EnrichmentInputs,
    FoldPlan,
    FrozenPool,
    InvariantSettings,
    MessageExclusions,
    PairBuild,
    PairBuilder,
    PairingArtifacts,
)
from message_frames import messages_frame, raw_frame
from pairing_frames import REPOSITORY_PAIRING, build_settings
from pairing_scenario import FOLDS, exclusions_for, pairing_inputs, pool_rows, rulesets_frame

QUOTA = 12
TARGET_SHARE = 0.35
TRAINING_QUOTA = 2
POOL_FRACTION = 0.5
NEW_CHANNELS = 12
PER_NEW_CHANNEL = 3
KNOWN_CHANNEL_EXTRAS = 2
EXTERNAL_CHANNELS = 6
TRAINING_MESSAGES = 6
SEED = 42


def enrichment_settings(target_share: float = TARGET_SHARE) -> EnrichmentBuildSettings:
    return EnrichmentBuildSettings(
        output_dir=Path("enriched"),
        commands_dir=Path("commands"),
        target_share=target_share,
        training_only_pairs_per_ruleset=TRAINING_QUOTA,
    )


def frozen_build() -> PairBuild:
    inputs = pairing_inputs()
    settings = build_settings(outer_folds=FOLDS, messages_per_ruleset=QUOTA)
    return PairBuilder(settings, SEED).build(inputs, exclusions_for(inputs))


def _row(
    message_id: str, channel: str, language: str, source: str, *, training: bool = False
) -> dict[str, object]:
    return {
        "message_id": message_id,
        "channel_id": channel,
        "language": language,
        "text": f"new text of {message_id}",
        "source": "test/source" if source == "mined" else source,
        "platform": "discord" if source == "mined" else "external",
        "enrichment_source": source,
        "training_only": training,
        "draw_probability": 0.25,
    }


def new_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for language in ("en", "es"):
        for channel in range(NEW_CHANNELS):
            for index in range(PER_NEW_CHANNEL):
                name = f"discord:new-{language}-{channel}-{index}"
                rows.append(_row(name, f"discord:new-{language}-ch{channel}", language, "mined"))
        for index in range(KNOWN_CHANNEL_EXTRAS):
            name = f"discord:extra-{language}-{index}"
            rows.append(_row(name, f"discord:{language}-ch0", language, "mined"))
    for channel in range(EXTERNAL_CHANNELS):
        for index in range(PER_NEW_CHANNEL):
            civil = f"external:civil-{channel}-{index}"
            rows.append(_row(civil, f"external:civil-{channel}", "en", "civil_comments"))
            protest = f"external:protest-{channel}-{index}"
            rows.append(_row(protest, f"external:protest-{channel}", "es", "toxicity_protests_es"))
    rows.extend(
        _row(
            f"external:ai-{index}", "external:clandestino-ai", "es", "clandestino_ai", training=True
        )
        for index in range(TRAINING_MESSAGES)
    )
    return rows


def new_messages() -> pl.DataFrame:
    rows = new_rows()
    extra = pl.DataFrame(
        {
            "enrichment_source": [row["enrichment_source"] for row in rows],
            "training_only": [row["training_only"] for row in rows],
            "draw_probability": [row["draw_probability"] for row in rows],
        }
    )
    base = messages_frame(
        [{key: value for key, value in row.items() if key not in extra.columns} for row in rows]
    )
    return pl.concat([base, extra], how="horizontal")


def eligible_cells(messages: pl.DataFrame) -> pl.DataFrame:
    kept = messages.group_by("stratum", "language").len()
    return kept.select(
        "stratum",
        "language",
        (pl.col("len") / POOL_FRACTION).round().cast(pl.Int64).alias("eligible"),
    )


def frozen_pool(build: PairBuild) -> FrozenPool:
    messages = messages_frame(pool_rows())
    return FrozenPool(
        messages=messages,
        message_partitions=build.message_partitions,
        ruleset_partitions=build.ruleset_partitions,
        pairs=build.pairs,
        manifest=build.manifest,
        eligible=eligible_cells(messages),
        draws=pl.DataFrame(
            {"message_id": [build.pairs["message_id"][0]], "draw_probability": [0.25]},
            schema={"message_id": pl.String, "draw_probability": pl.Float64},
        ),
    )


def artifacts_of(
    frozen: FrozenPool, build: EnrichmentBuild, partitions: pl.DataFrame | None = None
) -> PairingArtifacts:
    flags = MessageExclusions(frozenset(frozen.messages["message_id"]), frozenset())
    mined = build.message_sources.filter(pl.col("source") == "mined")["message_id"]
    mined_flags = MessageExclusions(frozenset(mined), frozenset())
    return PairingArtifacts(
        pairs=build.pairs,
        ruleset_partitions=build.ruleset_partitions,
        message_partitions=build.message_partitions if partitions is None else partitions,
        messages=build.messages.select("message_id", "channel_id", "dup_group_id", "language"),
        rulesets=rulesets_frame(),
        manifest=build.pairing_manifest,
        exclusions=EnrichmentExclusions(flags, mined_flags).for_pool(build.message_sources),
    )


def combined_settings(plan: FoldPlan) -> InvariantSettings:
    combined = enrichment_settings().combined_plan(plan)
    return InvariantSettings.model_validate(
        REPOSITORY_PAIRING
        | {
            "output_dir": "out",
            "outer_folds": FOLDS,
            "messages_per_ruleset": combined.messages_per_ruleset,
            "heldout_messages_per_ruleset": combined.heldout_messages_per_ruleset,
            "fold_language_share_tolerance": 0.2,
            "fold_size_tolerance": 0.5,
        }
    )


def pool_counts() -> EnrichmentPoolCounts:
    return EnrichmentPoolCounts(
        mined_in=0,
        external_in=0,
        dropped_command_only=0,
        dropped_language={},
        dropped_parent_of_frozen=0,
        dropped_duplicate_of_frozen=0,
        dropped_training_only_twin=0,
        kept={},
    )


def enrich(
    build: PairBuild | None = None, settings: EnrichmentBuildSettings | None = None
) -> tuple[FrozenPool, EnrichmentBuild]:
    frozen_result = build or frozen_build()
    frozen = frozen_pool(frozen_result)
    plan = frozen_result.manifest.settings
    builder = EnrichmentBuilder(
        settings or enrichment_settings(), plan, plan.placement_tolerance, SEED
    )
    raw = raw_frame([{"message_id": row["message_id"]} for row in pool_rows()]).lazy()
    inputs = EnrichmentInputs(frozen, new_messages(), pool_counts(), raw, MinorSexualGuard())
    return frozen, builder.build(inputs)
