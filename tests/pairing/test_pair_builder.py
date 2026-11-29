import polars as pl
import pytest

from banhammer.messages import validate_frame
from banhammer.pairing import (
    Invariant,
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
from pairing_scenario import POOL_COLUMNS, clusters_frame, pairing_inputs, pool_rows, rulesets_frame


def build(seed: int = 42, **overrides: object) -> PairBuild:
    settings = build_settings(**({"n_folds": 2, "messages_per_ruleset": 20} | overrides))
    return PairBuilder(settings, seed).build(pairing_inputs())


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
    result = PairBuilder(settings, 1).build(source)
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
        PairBuilder(build_settings(n_folds=5), 1).build(pairing_inputs())


def test_the_manifest_records_the_seed_and_the_message_counts() -> None:
    result = build()
    counts = result.manifest.counts
    assert result.manifest.seed == 42
    assert counts.channels == 48
    left_out = sum(counts.left_out_no_ruleset.values()) + sum(counts.left_out_group_cut.values())
    assert sum(counts.messages_per_partition.values()) + left_out == 240
    assert sum(counts.pairs_per_partition.values()) == result.pairs.height
