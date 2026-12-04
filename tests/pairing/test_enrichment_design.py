from collections.abc import Mapping

import numpy as np
import polars as pl
import pytest

from banhammer.messages import (
    DuplicateGrouper,
    EnrichedPoolBuilder,
    LanguageFilter,
    LanguageSettings,
    MinorSexualGuard,
    NearDuplicateFinder,
    TranslationCandidateFinder,
)
from banhammer.pairing import (
    DrawPlans,
    EnrichmentFoldAssigner,
    FoldPlan,
    FrozenPrefix,
    InclusionProbabilityError,
    PairInclusion,
    expand_training_only_roles,
    resolve_parents,
)
from banhammer.pairing.enrichment_dealer import PARTITION_COLUMNS
from banhammer.pairing.role_checks import RoleChecks
from dedup_corpus import dedup_settings, search
from enrichment_scenario import artifacts_of, combined_settings, enrich, new_messages
from message_frames import messages_frame, raw_frame


class HashedEmbedder:
    def encode(self, texts: list[str]) -> np.ndarray:
        rows = [np.random.default_rng(sum(map(ord, text))).normal(size=64) for text in texts]
        matrix = np.stack(rows) if rows else np.empty((0, 64))
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return (matrix / np.where(norms == 0, 1, norms)).astype(np.float32)


def grouper() -> DuplicateGrouper:
    config = dedup_settings()
    return DuplicateGrouper(
        NearDuplicateFinder(config),
        TranslationCandidateFinder(HashedEmbedder(), search(config.k, config.candidate_floor)),
        config,
    )


FRAME_FOLD = 1


def plans(frozen_quota: int, enriched_quota: int) -> DrawPlans:
    folds = 2
    return DrawPlans(
        FoldPlan(
            outer_folds=folds,
            messages_per_ruleset=frozen_quota,
            heldout_messages_per_ruleset=frozen_quota,
        ),
        FoldPlan(
            outer_folds=folds,
            messages_per_ruleset=enriched_quota,
            heldout_messages_per_ruleset=enriched_quota,
        ),
        0,
    )


def design_row(
    message_id: str, *, new: bool, pool: float, draw: float, training: bool = False
) -> dict[str, object]:
    return {
        "message_id": message_id,
        "language": "es",
        "dup_group_id": message_id,
        "fold": None if training else FRAME_FOLD,
        "source": "mined" if new else "random",
        "training_only": training,
        "is_new": new,
        "pool_probability": pool,
        "draw_probability": draw,
    }


def design(rows: list[dict[str, object]]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={
            "message_id": pl.String,
            "language": pl.String,
            "dup_group_id": pl.String,
            "fold": pl.Int64,
            "source": pl.String,
            "training_only": pl.Boolean,
            "is_new": pl.Boolean,
            "pool_probability": pl.Float64,
            "draw_probability": pl.Float64,
        },
    )


RULESETS = pl.DataFrame(
    {"ruleset_id": ["r"], "fold": [FRAME_FOLD]}, schema={"ruleset_id": pl.String, "fold": pl.Int64}
)


def pairs_of(ids: list[str]) -> pl.DataFrame:
    return pl.DataFrame(
        {"pair_id": [f"p-{i}" for i in ids], "ruleset_id": ["r"] * len(ids), "message_id": ids}
    )


def test_the_inclusion_probability_adds_the_frozen_draw_and_the_enriched_draw() -> None:
    rows = [design_row(f"f{i}", new=False, pool=0.5, draw=0.0) for i in range(4)]
    rows += [design_row("fm", new=False, pool=0.5, draw=0.25)]
    rows += [design_row(f"n{i}", new=True, pool=0.0, draw=0.25) for i in range(2)]
    ids = [row["message_id"] for row in rows]
    result = PairInclusion(plans(2, 1)).compute(pairs_of(ids), design(rows), RULESETS)
    by_pair = dict(zip(result["pair_id"], result["inclusion_probability"], strict=True))
    frozen_share = 2 / 5
    enriched_share = 1 / 2
    assert by_pair["p-f0"] == pytest.approx(0.5 * frozen_share)
    assert by_pair["p-fm"] == pytest.approx(0.5 * frozen_share + 0.5 * 0.25 * enriched_share)
    assert by_pair["p-n0"] == pytest.approx(0.25 * enriched_share)
    assert result["source"].to_list() == ["random"] * 5 + ["mined"] * 2


def test_a_probability_above_one_is_raised_not_clipped() -> None:
    rows = [
        design_row("a", new=False, pool=1.0, draw=0.0),
        design_row("b", new=True, pool=0.0, draw=1.0),
    ]
    over = PairInclusion(plans(1, 1)).compute(pairs_of(["a"]), design(rows[:1]), RULESETS)
    assert over["inclusion_probability"].to_list() == [1.0]
    broken = [
        design_row("a", new=False, pool=1.0, draw=1.0),
        design_row("b", new=True, pool=1.0, draw=1.0),
    ]
    with pytest.raises(InclusionProbabilityError, match="above 1"):
        PairInclusion(plans(5, 5)).compute(pairs_of(["a", "b"]), design(broken), RULESETS)


def test_the_weights_of_a_replayed_two_stage_design_add_up_to_the_population() -> None:
    rng = np.random.default_rng(11)
    population = [f"m{i:02d}" for i in range(60)]
    stratum_a, stratum_b = population[:30], population[30:]
    pi_a, pi_b = 10 / 30, 5 / 30
    totals = []
    for _ in range(300):
        frozen = set(rng.choice(stratum_a, 10, replace=False)) | set(
            rng.choice(stratum_b, 5, replace=False)
        )
        outside = [m for m in population if m not in frozen]
        mined = set(rng.choice(outside, 15, replace=False))
        drawn_frozen = rng.choice(sorted(frozen), 5, replace=False)
        drawn_mined = rng.choice(sorted(mined), 3, replace=False)
        rows = [
            design_row(m, new=False, pool=pi_a if m in stratum_a else pi_b, draw=15 / 45)
            for m in sorted(frozen)
        ]
        rows += [
            design_row(m, new=True, pool=pi_a if m in stratum_a else pi_b, draw=15 / 45)
            for m in sorted(mined)
        ]
        sampled = [*drawn_frozen, *drawn_mined]
        result = PairInclusion(plans(5, 3)).compute(pairs_of(sampled), design(rows), RULESETS)
        totals.append(float((1 / result["inclusion_probability"]).sum()))
    assert np.mean(totals) == pytest.approx(60, rel=0.05)


def test_a_training_only_message_is_drawn_by_its_own_probability_alone() -> None:
    rows = [design_row(f"t{i}", new=True, pool=0.0, draw=0.5, training=True) for i in range(4)]
    plan = DrawPlans(plans(2, 1).frozen, plans(2, 1).enriched, 2)
    result = PairInclusion(plan).compute(pairs_of(["t0"]), design(rows), RULESETS)
    assert result["inclusion_probability"].to_list() == [pytest.approx(0.5 * 2 / 4)]


def test_the_training_only_roles_are_training_rows_of_every_fold_but_that_of_the_ruleset() -> None:
    sampled = pl.DataFrame(
        {"pair_id": ["p"], "ruleset_id": ["r"], "message_id": ["t"], "language": ["es"]}
    )
    rulesets = pl.DataFrame(
        {"ruleset_id": ["r"], "fold": [2]}, schema={"ruleset_id": pl.String, "fold": pl.Int64}
    )
    roles = expand_training_only_roles(sampled, rulesets, 5)
    assert roles["fold"].to_list() == [1, 3, 4, 5]
    assert set(roles["role"]) == {"train"}
    assert set(roles["ruleset_heldout"]) == {False}


def test_a_flagged_parent_gives_no_context_but_a_clean_one_does() -> None:
    pool = messages_frame(
        [
            {"message_id": "clean", "parent_message_id": "p-ok", "text": "a reply"},
            {"message_id": "child", "parent_message_id": "p-bad", "text": "a clean child"},
        ]
    )
    raw = raw_frame(
        [
            {"message_id": "p-ok", "text": "an innocent parent"},
            {"message_id": "p-bad", "text": "contenido sexual con una menor de edad"},
        ]
    ).lazy()
    folds = pl.DataFrame(
        {"message_id": ["clean", "child"], "fold": [1, 1], "left_out_reason": [None, None]},
        schema={"message_id": pl.String, "fold": pl.Int64, "left_out_reason": pl.String},
    )
    ids = pl.Series(["clean", "child"])
    guarded = resolve_parents(ids, pool, raw, folds, MinorSexualGuard())
    frame = guarded.frame.sort("message_id")
    assert frame["parent_text"].to_list() == [None, "an innocent parent"]
    assert frame["context_source"].to_list() == ["none", "reply_link"]
    assert guarded.counts.minor_parent == 1
    unguarded = resolve_parents(ids, pool, raw, folds)
    assert unguarded.counts.minor_parent == 0
    assert unguarded.frame["parent_text"].null_count() == 0


def test_the_frozen_rows_stay_the_prefix_of_the_enriched_tables() -> None:
    frozen, build = enrich()
    tables = {
        "messages": build.messages,
        "message_partitions": build.message_partitions,
        "ruleset_partitions": build.ruleset_partitions,
        "pairs": build.pairs,
    }
    prefix = build.manifest.frozen_prefix
    assert prefix.violations(tables) == ()
    assert prefix.pairs.rows == frozen.pairs.height
    moved = tables | {"pairs": build.pairs.reverse()}
    assert prefix.violations(moved) == (
        f"pairs: the first {prefix.pairs.rows} rows are not the frozen rows",
    )
    shorter = tables | {"messages": build.messages.head(3)}
    assert len(prefix.violations(shorter)) == 1


def test_a_hash_of_a_table_changes_with_any_cell() -> None:
    table = pl.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    prefix = FrozenPrefix.of(
        dict.fromkeys(("messages", "message_partitions", "ruleset_partitions", "pairs"), table)
    )
    changed = table.with_columns(pl.Series("b", ["x", "z"]))
    assert prefix.violations(
        dict.fromkeys(("messages", "message_partitions", "ruleset_partitions", "pairs"), changed)
    )


def test_a_paired_message_in_no_fold_must_be_training_only() -> None:
    frozen, build = enrich()
    artifacts = artifacts_of(frozen, build)
    checks = RoleChecks(artifacts, combined_settings(frozen.manifest.settings))
    assert checks.null_fold_is_training_only() == ()
    paired = build.pairs.filter(pl.col("role") == "test")["message_id"][0]
    broken = build.message_partitions.with_columns(
        pl.when(pl.col("message_id") == paired).then(None).otherwise(pl.col("fold")).alias("fold")
    )
    artifacts_broken = artifacts_of(frozen, build, partitions=broken)
    found = RoleChecks(artifacts_broken, combined_settings(frozen.manifest.settings))
    assert found.null_fold_is_training_only()


def test_the_dealer_keeps_known_channels_whole_and_leaves_training_only_in_no_fold() -> None:
    frozen, _ = enrich()
    new = new_messages()
    inputs = new.select("message_id", "channel_id", "language", "dup_group_id", "training_only")
    placed = EnrichmentFoldAssigner(5, 0.2).assign(frozen.message_partitions, inputs)
    assert placed["message_id"].to_list() == new["message_id"].to_list()
    assert placed.columns == list(PARTITION_COLUMNS)
    training = placed.join(inputs.select("message_id", "training_only"), on="message_id").filter(
        "training_only"
    )
    assert training["fold"].null_count() == training.height
    assert set(training["left_out_reason"]) == {"training_only"}
    per_channel = (
        placed.join(inputs.select("message_id", "channel_id"), on="message_id")
        .filter(pl.col("fold").is_not_null())
        .group_by("channel_id")
        .agg(pl.col("fold").n_unique())
    )
    assert per_channel["fold"].max() == 1


class LanguageByPrefix:
    def confidences(self, text: str) -> Mapping[str, float]:
        if text.startswith("hola"):
            return {"es": 0.95, "en": 0.05}
        if text.startswith("hello"):
            return {"es": 0.05, "en": 0.95}
        return {"es": 0.0, "en": 0.0, "pt": 1.0}


def pool_builder() -> EnrichedPoolBuilder:
    language = LanguageSettings(
        detector_languages=("en", "es", "pt"), min_length=1, confidence=0.5, mixed_confidence=0.9
    )
    return EnrichedPoolBuilder(LanguageFilter(LanguageByPrefix(), language), grouper())


def mined_rows(rows: list[tuple[str, str, str | None]]) -> pl.DataFrame:
    raw = raw_frame(
        [
            {"message_id": i, "text": t, "parent_message_id": p, "channel_id": "discord:new"}
            for i, t, p in rows
        ]
    )
    return raw.drop("is_bot").with_columns(
        pl.Series("draw_probability", [0.5] * len(rows)), pl.Series("stratum", [1] * len(rows))
    )


def external_rows() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "message_id": ["external:x:1", "external:x:2"],
            "source": ["civil_comments", "clandestino_ai"],
            "channel_id": ["external:civil:0", "external:ai"],
            "text": ["hello from the outside", "hola de la maquina"],
            "language": ["en", "es"],
            "training_only": [False, True],
            "draw_probability": [0.4, 1.0],
        }
    )


def test_the_new_rows_drop_commands_other_languages_parents_and_twins_of_the_frozen_pool() -> None:
    frozen = messages_frame(
        [
            {"message_id": "f1", "text": "hola amigo mio como estas hoy", "language": "es"},
            {
                "message_id": "f2",
                "text": "hello my friend how are you",
                "language": "en",
                "parent_message_id": None,
            },
        ]
    )
    mined = mined_rows(
        [
            ("n-ok", "hola otra cosa distinta aqui", None),
            ("n-cmd", "hola comando", None),
            ("n-pt", "obrigado por tudo", None),
            ("n-twin", "hola amigo mio como estas hoy", None),
            ("f1-child", "hola hijo", "n-parent"),
        ]
    )
    result = pool_builder().build(frozen, mined, external_rows(), frozenset({"n-cmd"}))
    counts = result.counts
    assert counts.dropped_command_only == 1
    assert counts.dropped_language == {"too_short": 0, "low_confidence": 0, "other_language": 1}
    assert counts.dropped_duplicate_of_frozen == 1
    assert counts.kept == {"mined": 2, "civil_comments": 1, "clandestino_ai": 1}
    kept = result.messages
    assert set(kept["message_id"]) == {"n-ok", "f1-child", "external:x:1", "external:x:2"}
    assert kept["draw_probability"].null_count() == 0
    assert set(kept.filter(pl.col("training_only"))["message_id"]) == {"external:x:2"}
    assert kept["message_id"].to_list()[:2] == ["n-ok", "f1-child"]
