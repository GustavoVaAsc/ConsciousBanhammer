from collections import Counter

import polars as pl
import pytest

from banhammer.pairing import MessagePartitioner, PartitionError
from pairing_frames import pool_messages, rulesets_with_partitions

NAMES = ("test", "fold_1", "fold_2")


def assigned(messages: pl.DataFrame, rulesets: pl.DataFrame) -> pl.DataFrame:
    return MessagePartitioner(NAMES, 0.1).assign(messages, rulesets)


def english_pool(channels: int = 40, per_channel: int = 5) -> pl.DataFrame:
    return pool_messages(
        [
            (f"m{channel}-{index}", f"ch{channel}", "en", f"m{channel}-{index}")
            for channel in range(channels)
            for index in range(per_channel)
        ]
    )


def test_a_channel_is_never_split_between_partitions() -> None:
    rulesets = rulesets_with_partitions([("a", "en", "test"), ("b", "en", "fold_1")])
    result = assigned(english_pool(), rulesets)
    per_channel = result.group_by("channel_id").agg(pl.col("partition").n_unique().alias("n"))
    assert per_channel["n"].max() == 1


def test_messages_are_shared_in_proportion_to_the_rulesets_of_their_language() -> None:
    rulesets = rulesets_with_partitions(
        [("a", "en", "test"), ("b", "en", "fold_1"), ("c", "en", "fold_1"), ("d", "en", "fold_2")]
    )
    counts = Counter(assigned(english_pool(), rulesets)["partition"].to_list())
    assert abs(counts["test"] - 50) <= 10
    assert abs(counts["fold_1"] - 100) <= 10
    assert abs(counts["fold_2"] - 50) <= 10
    assert sum(counts.values()) == 200


def test_every_message_of_the_pool_has_one_row() -> None:
    rulesets = rulesets_with_partitions([("a", "en", "test"), ("b", "en", "fold_1")])
    pool = english_pool()
    result = assigned(pool, rulesets)
    assert result["message_id"].to_list() == pool["message_id"].to_list()
    assert result.columns == [
        "message_id",
        "channel_id",
        "language",
        "dup_group_id",
        "partition",
        "left_out_reason",
    ]


def test_a_message_is_left_out_when_its_partition_has_no_ruleset_of_its_language() -> None:
    rulesets = rulesets_with_partitions([("a", "en", "test"), ("b", "es", "fold_1")])
    pool = pool_messages(
        [("m1", "c1", "en", "m1"), ("m2", "c1", "es", "m2")]
        + [(f"e{i}", f"ce{i}", "en", f"e{i}") for i in range(10)]
        + [(f"s{i}", f"cs{i}", "es", f"s{i}") for i in range(10)]
    )
    result = assigned(pool, rulesets)
    shared = result.filter(pl.col("channel_id") == "c1")
    assert shared["partition"].null_count() == 1
    assert shared["left_out_reason"].drop_nulls().to_list() == ["no_ruleset"]
    only = result.filter(pl.col("channel_id") != "c1")
    assert only["partition"].null_count() == 0
    assert set(only.filter(pl.col("language") == "en")["partition"]) == {"test"}
    assert set(only.filter(pl.col("language") == "es")["partition"]) == {"fold_1"}


def test_a_duplicate_group_in_two_partitions_keeps_its_larger_part_only() -> None:
    rulesets = rulesets_with_partitions([("a", "en", "test"), ("b", "en", "fold_1")])
    filler = [(f"f{i}-{j}", f"cf{i}", "en", f"f{i}-{j}") for i in range(20) for j in range(3)]
    pool = pool_messages(
        [
            ("big1", "cbig", "en", "g"),
            ("big2", "cbig", "en", "g"),
            ("big3", "cbig", "en", "g"),
            ("small", "csmall", "en", "g"),
            *filler,
        ]
    )
    result = assigned(pool, rulesets)
    group = result.filter(pl.col("dup_group_id") == "g")
    kept = group.filter(pl.col("partition").is_not_null())["partition"].n_unique()
    assert kept <= 1
    big_partition = result.filter(pl.col("channel_id") == "cbig")["partition"][0]
    assert big_partition is not None
    assert result.filter(pl.col("message_id") == "small")["partition"][0] in (None, big_partition)


def test_no_duplicate_group_ends_up_in_two_partitions() -> None:
    rulesets = rulesets_with_partitions(
        [("a", "en", "test"), ("b", "en", "fold_1"), ("c", "en", "fold_2")]
    )
    pool = pool_messages(
        [
            (f"m{channel}-{index}", f"ch{channel}", "en", f"g{channel % 10}-{index % 3}")
            for channel in range(30)
            for index in range(6)
        ]
    )
    result = assigned(pool, rulesets).filter(pl.col("partition").is_not_null())
    per_group = result.group_by("dup_group_id").agg(pl.col("partition").n_unique().alias("n"))
    assert per_group["n"].max() == 1
    per_channel = result.group_by("channel_id").agg(pl.col("partition").n_unique().alias("n"))
    assert per_channel["n"].max() == 1


def test_the_assignment_does_not_depend_on_row_order() -> None:
    rulesets = rulesets_with_partitions([("a", "en", "test"), ("b", "en", "fold_1")])
    pool = english_pool()
    forward = assigned(pool, rulesets).sort("message_id")
    backward = assigned(pool.reverse(), rulesets).sort("message_id")
    assert forward.equals(backward)


def shared_groups_pool(pairs_of_channels: int = 20, per_channel: int = 5) -> pl.DataFrame:
    return pool_messages(
        [
            (f"m{channel}-{index}", f"ch{channel}", "en", f"g{channel // 2}-{index}")
            for channel in range(2 * pairs_of_channels)
            for index in range(per_channel)
        ]
    )


def test_channels_sharing_duplicate_groups_are_kept_together_when_the_targets_allow() -> None:
    rulesets = rulesets_with_partitions(
        [("a", "en", "test"), ("b", "en", "fold_1"), ("c", "en", "fold_2")]
    )
    pool = shared_groups_pool()
    result = assigned(pool, rulesets)
    retained = result["partition"].is_not_null().sum() / pool.height
    assert retained >= 0.95
    counts = Counter(result["partition"].drop_nulls().to_list())
    assert max(counts.values()) <= pool.height / 3 * 1.15


def test_a_group_cut_back_is_marked_as_cut_and_nothing_else_is_left_out() -> None:
    rulesets = rulesets_with_partitions([("a", "en", "test"), ("b", "en", "fold_1")])
    filler = [(f"f{i}-{j}", f"cf{i}", "en", f"f{i}-{j}") for i in range(20) for j in range(3)]
    pool = pool_messages(
        [
            ("big1", "cbig", "en", "g"),
            ("big2", "cbig", "en", "g"),
            ("small", "csmall", "en", "g"),
            *filler,
        ]
    )
    result = MessagePartitioner(NAMES, 0.0).assign(pool, rulesets)
    left_out = result.filter(pl.col("partition").is_null())
    assert set(left_out["left_out_reason"]) <= {"group_cut"}
    assert result.filter(pl.col("partition").is_not_null())["left_out_reason"].null_count() == (
        result["partition"].is_not_null().sum()
    )


def test_a_partition_with_rulesets_that_gets_no_message_of_their_language_is_an_error() -> None:
    rulesets = rulesets_with_partitions([("a", "en", "test"), ("b", "en", "fold_1")])
    with pytest.raises(PartitionError, match=r"en/(test|fold_1)"):
        assigned(english_pool(channels=1), rulesets)


def test_a_language_without_messages_in_the_pool_is_an_error() -> None:
    rulesets = rulesets_with_partitions([("a", "en", "test"), ("b", "es", "fold_1")])
    with pytest.raises(PartitionError, match="es/fold_1"):
        assigned(english_pool(), rulesets)
