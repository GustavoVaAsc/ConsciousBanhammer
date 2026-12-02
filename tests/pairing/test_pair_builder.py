import polars as pl
import pytest

from banhammer.messages import validate_frame
from banhammer.pairing import (
    ExclusionCoverageError,
    Invariant,
    MessageExclusions,
    PairBuild,
    PairBuilder,
    PairingArtifacts,
    PairingInputs,
    PairsSchema,
    PartitionError,
    SplitInvariantChecker,
)
from message_frames import raw_frame
from pairing_frames import INVARIANT_SETTINGS, build_settings
from pairing_scenario import (
    POOL_COLUMNS,
    clusters_frame,
    exclusions_for,
    pairing_inputs,
    pool_rows,
    rulesets_frame,
)


def build(seed: int = 42, **overrides: object) -> PairBuild:
    settings = build_settings(**({"n_folds": 2, "messages_per_ruleset": 20} | overrides))
    inputs = pairing_inputs()
    return PairBuilder(settings, seed).build(inputs, exclusions_for(inputs))


def test_every_ruleset_gets_the_configured_number_of_pairs() -> None:
    result = build()
    assert result.pairs.group_by("ruleset_id").len()["len"].to_list() == [20] * 6
    assert result.manifest.counts.pair_shortfall == {}


def test_the_pairs_satisfy_their_schema() -> None:
    validate_frame(PairsSchema, build().pairs)


@pytest.mark.parametrize("invariant", list(Invariant))
def test_the_built_artifacts_break_no_split_invariant(invariant: Invariant) -> None:
    result = build()
    artifacts = PairingArtifacts(
        pairs=result.pairs,
        ruleset_partitions=result.ruleset_partitions,
        message_partitions=result.message_partitions,
        messages=pairing_inputs().messages.select(
            "message_id", "channel_id", "dup_group_id", "language"
        ),
        rulesets=rulesets_frame(),
        clusters=clusters_frame(),
        manifest=result.manifest,
        exclusions=exclusions_for(pairing_inputs()),
    )
    settings = INVARIANT_SETTINGS.model_copy(update={"messages_per_ruleset": 20})
    assert SplitInvariantChecker(artifacts, settings).violations(invariant) == ()


def test_one_ruleset_per_language_is_held_out_and_the_rest_fill_the_folds() -> None:
    counts = build().manifest.counts
    assert len(counts.held_out) == 2
    assert counts.rulesets_per_partition == {"fold_1": 2, "fold_2": 2, "test": 2}
    assert counts.holdout_without_new_cluster == ()


def test_the_same_seed_gives_the_same_pairs_and_another_seed_a_different_draw() -> None:
    assert build(7).pairs.equals(build(7).pairs)
    assert not build(7).pairs.equals(build(8).pairs)


def test_a_parent_in_the_pool_travels_with_the_pair() -> None:
    pairs = build(messages_per_ruleset=200).pairs
    replies = pairs.filter(pl.col("message_id").str.ends_with("-3"))
    assert replies.height > 0
    assert replies["context_source"].unique().to_list() == ["reply_link"]
    assert (replies["parent_text"] == "message " + replies["parent_message_id"]).all()
    assert pairs.filter(pl.col("message_id").str.ends_with("-2"))[
        "context_source"
    ].unique().to_list() == ["none"]


def test_a_parent_missing_from_the_pool_is_taken_from_the_raw_messages() -> None:
    rows = pool_rows()
    orphan = {**rows[3], "parent_message_id": "discord:elsewhere"}
    pool = (
        pl.DataFrame([*rows[:3], orphan, *rows[4:]])
        .with_columns(dup_group_id=pl.col("message_id"))
        .select(POOL_COLUMNS)
    )
    raw = raw_frame(
        [{"message_id": row["message_id"]} for row in rows]
        + [
            {
                "message_id": "discord:elsewhere",
                "channel_id": orphan["channel_id"],
                "text": "from the raw messages",
            }
        ]
    )
    source = PairingInputs(rulesets_frame(), clusters_frame(), pool, raw.lazy())
    settings = build_settings(n_folds=2, messages_per_ruleset=200)
    result = PairBuilder(settings, 1).build(source, exclusions_for(source))
    row = result.pairs.filter(pl.col("message_id") == orphan["message_id"])
    assert row.height > 0
    assert set(row["parent_text"]) == {"from the raw messages"}
    assert result.manifest.counts.parents.from_raw == 1


def test_a_small_pool_is_recorded_as_a_shortfall() -> None:
    counts = build(messages_per_ruleset=100_000).manifest.counts
    assert set(counts.pair_shortfall) == set(counts.pairs_per_ruleset)
    assert all(missing > 0 for missing in counts.pair_shortfall.values())


def test_too_few_training_rulesets_for_the_folds_is_an_error() -> None:
    with pytest.raises(PartitionError):
        inputs = pairing_inputs()
        PairBuilder(build_settings(n_folds=5), 1).build(inputs, exclusions_for(inputs))


def test_the_manifest_records_the_seed_and_the_message_counts() -> None:
    result = build()
    counts = result.manifest.counts
    assert result.manifest.seed == 42
    assert counts.channels == 48
    left_out = sum(counts.left_out_no_ruleset.values()) + sum(counts.left_out_group_cut.values())
    assert sum(counts.messages_per_partition.values()) + left_out == 240
    assert sum(counts.pairs_per_partition.values()) == result.pairs.height


def build_excluding(suffixes: tuple[str, ...], **overrides: object) -> PairBuild:
    inputs = pairing_inputs()
    excluded = [
        message_id for message_id in inputs.messages["message_id"] if message_id.endswith(suffixes)
    ]
    settings = build_settings(**({"n_folds": 2, "messages_per_ruleset": 200} | overrides))
    return PairBuilder(settings, 42).build(inputs, exclusions_for(inputs, excluded))


@pytest.mark.parametrize("invariant", list(Invariant))
def test_the_artifacts_built_with_exclusions_break_no_split_invariant(
    invariant: Invariant,
) -> None:
    inputs = pairing_inputs()
    result = build_excluding(("-1", "-4"), messages_per_ruleset=20)
    artifacts = PairingArtifacts(
        pairs=result.pairs,
        ruleset_partitions=result.ruleset_partitions,
        message_partitions=result.message_partitions,
        messages=inputs.messages.select("message_id", "channel_id", "dup_group_id", "language"),
        rulesets=rulesets_frame(),
        clusters=clusters_frame(),
        manifest=result.manifest,
        exclusions=exclusions_for(
            inputs, [m for m in inputs.messages["message_id"] if m.endswith(("-1", "-4"))]
        ),
    )
    settings = INVARIANT_SETTINGS.model_copy(update={"messages_per_ruleset": 20})
    assert SplitInvariantChecker(artifacts, settings).violations(invariant) == ()


def test_an_excluded_message_is_never_the_message_of_a_pair() -> None:
    result = build_excluding(("-1", "-4"))
    assert result.pairs.filter(pl.col("message_id").str.ends_with("-1")).is_empty()
    assert result.pairs.filter(pl.col("message_id").str.ends_with("-4")).is_empty()
    assert result.pairs.filter(pl.col("message_id").str.ends_with("-0")).height > 0


def test_excluded_messages_are_listed_in_no_partition_with_their_reason() -> None:
    result = build_excluding(("-1",))
    excluded = result.message_partitions.filter(pl.col("message_id").str.ends_with("-1"))
    assert excluded.height == 48
    assert excluded["partition"].null_count() == 48
    assert excluded["left_out_reason"].unique().to_list() == ["command_only"]
    assert result.message_partitions["message_id"].to_list() == (
        pairing_inputs().messages["message_id"].to_list()
    )


def test_the_manifest_counts_the_excluded_messages_per_language() -> None:
    counts = build_excluding(("-1", "-4")).manifest.counts
    assert counts.left_out_command_only == {"en": 48, "es": 48}
    left_out = (
        sum(counts.left_out_no_ruleset.values())
        + sum(counts.left_out_group_cut.values())
        + sum(counts.left_out_command_only.values())
    )
    assert sum(counts.messages_per_partition.values()) + left_out == 240


def test_nothing_excluded_leaves_the_build_as_it_was() -> None:
    plain = build_excluding((), messages_per_ruleset=20)
    assert plain.manifest.counts.left_out_command_only == {}
    assert plain.pairs.equals(build().pairs)


def test_an_excluded_message_is_still_the_parent_of_a_reply() -> None:
    result = build_excluding(("-2",))
    replies = result.pairs.filter(pl.col("message_id").str.ends_with("-3"))
    assert replies.height > 0
    assert replies["context_source"].unique().to_list() == ["reply_link"]
    assert replies["parent_message_id"].str.ends_with("-2").all()
    assert result.manifest.counts.parents.from_pool == replies["message_id"].n_unique()


def test_excluded_messages_take_no_share_of_the_partition_targets() -> None:
    counts = build_excluding(("-0", "-1", "-2")).manifest.counts
    assert counts.left_out_command_only == {"en": 72, "es": 72}
    assert sum(counts.messages_per_partition.values()) == 96


def test_a_language_with_every_message_excluded_cannot_fill_its_partitions() -> None:
    with pytest.raises(PartitionError):
        build_excluding(("-0", "-1", "-2", "-3", "-4"))


def test_flags_that_miss_a_pool_message_are_an_error_before_anything_is_built() -> None:
    inputs = pairing_inputs()
    short = MessageExclusions(exclusions_for(inputs).judged_ids - {"discord:en-0-0"}, frozenset())
    with pytest.raises(ExclusionCoverageError):
        PairBuilder(build_settings(n_folds=2), 1).build(inputs, short)


def test_a_flag_for_a_message_outside_the_pool_is_an_error() -> None:
    inputs = pairing_inputs()
    extra = MessageExclusions(exclusions_for(inputs).judged_ids | {"discord:ghost"}, frozenset())
    with pytest.raises(ExclusionCoverageError):
        PairBuilder(build_settings(n_folds=2), 1).build(inputs, extra)


DUPLICATE_GROUPS = {
    "discord:en-0-0": "three",
    "discord:en-1-0": "three",
    "discord:en-2-0": "three",
    "discord:en-3-0": "two",
    "discord:en-4-0": "two",
}


def duplicate_group_inputs() -> PairingInputs:
    """Six channels of three messages per language, a group of three and a group of two (en)."""
    rows = [
        {
            "message_id": f"discord:{language}-{channel}-{index}",
            "channel_id": f"discord:{language}-ch{channel}",
            "language": language,
            "text": "a message",
            "parent_message_id": None,
        }
        for language in ("en", "es")
        for channel in range(6)
        for index in range(3)
    ]
    pool = (
        pl.DataFrame(rows, schema_overrides={"parent_message_id": pl.String})
        .with_columns(
            pl.col("message_id").replace_strict(DUPLICATE_GROUPS, default=None).alias("shared"),
        )
        .with_columns(pl.coalesce("shared", "message_id").alias("dup_group_id"))
        .select(POOL_COLUMNS)
    )
    raw = raw_frame([{"message_id": row["message_id"]} for row in rows])
    return PairingInputs(rulesets_frame(), clusters_frame(), pool, raw.lazy())


def build_duplicate_groups(excluded: list[str]) -> PairBuild:
    inputs = duplicate_group_inputs()
    settings = build_settings(n_folds=2, messages_per_ruleset=200, placement_tolerance=0.0)
    return PairBuilder(settings, 42).build(inputs, exclusions_for(inputs, excluded))


def test_a_group_of_three_with_no_exclusion_loses_one_member_to_the_cut() -> None:
    result = build_duplicate_groups([])
    members = result.message_partitions.filter(pl.col("dup_group_id") == "three")
    assert members["left_out_reason"].to_list().count("group_cut") == 1
    assert result.manifest.counts.left_out_group_cut == {"en": 1}


def test_an_excluded_member_of_a_group_of_three_is_not_a_group_cut() -> None:
    result = build_duplicate_groups(["discord:en-0-0"])
    members = result.message_partitions.filter(pl.col("dup_group_id") == "three").sort("message_id")
    assert members["left_out_reason"].to_list() == ["command_only", None, "group_cut"]
    assert result.manifest.counts.left_out_command_only == {"en": 1}
    assert members["partition"].drop_nulls().n_unique() == 1
    cut = result.message_partitions.filter(pl.col("left_out_reason") == "group_cut")
    assert set(members["message_id"]) & set(cut["message_id"]) == {"discord:en-2-0"}


def test_the_kept_member_of_a_group_of_two_with_an_excluded_one_stays_pairable() -> None:
    result = build_duplicate_groups(["discord:en-3-0"])
    members = result.message_partitions.filter(pl.col("dup_group_id") == "two").sort("message_id")
    assert members["left_out_reason"].to_list() == ["command_only", None]
    paired = set(result.pairs["message_id"])
    assert "discord:en-4-0" in paired
    assert "discord:en-3-0" not in paired
