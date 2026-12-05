from collections.abc import Sequence
from pathlib import Path

import polars as pl

from banhammer.core.constants import Verdict
from banhammer.labeling import (
    DEV_HUMAN_LABELS_FILE_NAME,
    CommandStore,
    DevDrawFile,
    StepBLabellingStore,
    SyntheticExample,
    SyntheticStore,
)
from banhammer.rules import RuleCorpus, RulesStore
from banhammer.training_data import SourceLocations
from training_data_scenario import (
    RULESET_FOLDS,
    channels_frame,
    default_labels,
    human_label,
    labels_of,
    messages_frame,
    pair_id,
    pairs_frame,
    rulesets,
    sampling_frame,
)

DEV_PAIR = pair_id("alpha", 1, 1)
PAIRS_COLUMNS = [
    "pair_id",
    "ruleset_id",
    "message_id",
    "language",
    "fold",
    "role",
    "ruleset_heldout",
    "parent_message_id",
    "parent_channel_id",
    "parent_text",
    "context_source",
]


def locations(root: Path) -> SourceLocations:
    return SourceLocations(
        enriched_dir=root / "enriched",
        frozen_commands_dir=root / "frozen_commands",
        mined_commands_dir=root / "mined_commands",
        rules_dir=root / "rules",
        stepb_dir=root / "stepb",
        synthetic_dir=root / "synthetic",
        draw_dir=root / "review" / "messages",
    )


def write_pool(directory: Path) -> None:
    directory.mkdir(parents=True)
    linked = pl.col("parent_text").is_not_null()
    pairs = pairs_frame().with_columns(
        pl.when(linked).then(pl.lit("parent-channel")).alias("parent_channel_id"),
        pl.when(linked)
        .then(pl.lit("reply_link"))
        .otherwise(pl.lit("none"))
        .alias("context_source"),
    )
    pairs = pairs.select(PAIRS_COLUMNS)
    pairs.write_parquet(directory / "pairs.parquet")
    sampling_frame().write_parquet(directory / "pair_sampling.parquet")
    messages_frame().write_parquet(directory / "messages.parquet")
    folds = {
        row["message_id"]: row["fold"]
        for row in pairs.filter(pl.col("role") == "test").iter_rows(named=True)
    }
    partitions = channels_frame().with_columns(
        language=pl.lit("en"),
        dup_group_id=pl.col("message_id"),
        fold=pl.col("message_id").replace_strict(folds, return_dtype=pl.Int64),
        left_out_reason=pl.lit(None, dtype=pl.String),
    )
    partitions.write_parquet(directory / "message_partitions.parquet")


def write_workspace(
    root: Path,
    *,
    owner_label_on_dev_pair: bool = True,
    kept: Sequence[SyntheticExample] = (),
) -> SourceLocations:
    where = locations(root)
    write_pool(where.enriched_dir)
    no_texts = pl.DataFrame(
        schema={"message_id": pl.String, "text": pl.String, "invocation": pl.String}
    )
    CommandStore(where.frozen_commands_dir).write_texts(no_texts)
    CommandStore(where.mined_commands_dir).write_texts(no_texts)
    RulesStore(where.rules_dir).write_corpus(RuleCorpus(rulesets=rulesets()))
    StepBLabellingStore(where.stepb_dir).write_labels(labels_of(default_labels()))
    SyntheticStore(where.synthetic_dir).write_kept(kept)
    DevDrawFile(where.draw_dir).write([DEV_PAIR])
    labels = [human_label(DEV_PAIR, Verdict.V0, 0)] if owner_label_on_dev_pair else []
    (where.draw_dir / DEV_HUMAN_LABELS_FILE_NAME).write_text(
        "".join(label.model_dump_json() + "\n" for label in labels), encoding="utf-8"
    )
    return where


def ruleset_count() -> int:
    return len(RULESET_FOLDS)
