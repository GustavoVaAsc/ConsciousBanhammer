from collections import Counter

import polars as pl
import pytest

from banhammer.pairing import ChannelFoldAssigner, PartitionError
from pairing_frames import pool_messages

FOLDS = 3


def assigned(
    messages: pl.DataFrame, tolerance: float = 0.1, languages: tuple[str, ...] = ()
) -> pl.DataFrame:
    present = languages or tuple(sorted(set(messages["language"])))
    return ChannelFoldAssigner(FOLDS, tolerance).assign(messages, present)


def pool(
    channels: int = 40, per_channel: int = 5, language: str = "en", prefix: str = ""
) -> pl.DataFrame:
    return pool_messages(
        [
            (
                f"{prefix}m{channel}-{index}",
                f"{prefix}ch{channel}",
                language,
                f"{prefix}m{channel}-{index}",
            )
            for channel in range(channels)
            for index in range(per_channel)
        ]
    )


def bilingual_pool() -> pl.DataFrame:
    return pl.concat([pool(prefix="en-"), pool(language="es", prefix="es-")])


def test_a_channel_is_never_split_between_folds() -> None:
    per_channel = assigned(pool()).group_by("channel_id").agg(pl.col("fold").n_unique().alias("n"))
    assert per_channel["n"].max() == 1


def test_every_fold_gets_its_equal_share_of_each_language() -> None:
    result = assigned(bilingual_pool())
    for language in ("en", "es"):
        counts = Counter(result.filter(pl.col("language") == language)["fold"].to_list())
        assert set(counts) == {1, 2, 3}
        assert all(abs(count - 200 / 3) <= 12 for count in counts.values())
        assert sum(counts.values()) == 200


def test_every_message_of_the_pool_has_one_row_and_the_folds_are_integers() -> None:
    messages = pool()
    result = assigned(messages)
    assert result["message_id"].to_list() == messages["message_id"].to_list()
    assert result.columns == [
        "message_id",
        "channel_id",
        "language",
        "dup_group_id",
        "fold",
        "left_out_reason",
    ]
    assert result.schema["fold"] == pl.Int64
    assert set(result["fold"]) <= {1, 2, 3}


def test_a_channel_of_two_languages_goes_whole_to_one_fold() -> None:
    messages = pl.concat(
        [
            pool_messages([("m1", "shared", "en", "m1"), ("m2", "shared", "es", "m2")]),
            pool(prefix="en-"),
            pool(language="es", prefix="es-"),
        ]
    )
    result = assigned(messages).filter(pl.col("channel_id") == "shared")
    assert result["fold"].n_unique() == 1


def test_a_duplicate_group_in_two_folds_keeps_its_larger_part_only() -> None:
    filler = [(f"f{i}-{j}", f"cf{i}", "en", f"f{i}-{j}") for i in range(20) for j in range(3)]
    messages = pool_messages(
        [
            ("big1", "cbig", "en", "g"),
            ("big2", "cbig", "en", "g"),
            ("big3", "cbig", "en", "g"),
            ("small", "csmall", "en", "g"),
            *filler,
        ]
    )
    result = assigned(messages)
    group = result.filter(pl.col("dup_group_id") == "g")
    assert group.filter(pl.col("fold").is_not_null())["fold"].n_unique() <= 1
    big_fold = result.filter(pl.col("channel_id") == "cbig")["fold"][0]
    assert big_fold is not None
    assert result.filter(pl.col("message_id") == "small")["fold"][0] in (None, big_fold)


def test_no_duplicate_group_and_no_channel_ends_up_in_two_folds() -> None:
    messages = pool_messages(
        [
            (f"m{channel}-{index}", f"ch{channel}", "en", f"g{channel % 10}-{index % 3}")
            for channel in range(30)
            for index in range(6)
        ]
    )
    result = assigned(messages).filter(pl.col("fold").is_not_null())
    for key in ("dup_group_id", "channel_id"):
        assert result.group_by(key).agg(pl.col("fold").n_unique().alias("n"))["n"].max() == 1


def test_the_assignment_does_not_depend_on_row_order() -> None:
    messages = pool()
    forward = assigned(messages).sort("message_id")
    backward = assigned(messages.reverse()).sort("message_id")
    assert forward.equals(backward)


def test_channels_sharing_duplicate_groups_are_kept_together_when_the_targets_allow() -> None:
    messages = pool_messages(
        [
            (f"m{channel}-{index}", f"ch{channel}", "en", f"g{channel // 2}-{index}")
            for channel in range(40)
            for index in range(5)
        ]
    )
    result = assigned(messages)
    assert result["fold"].is_not_null().sum() / messages.height >= 0.95
    counts = Counter(result["fold"].drop_nulls().to_list())
    assert max(counts.values()) <= messages.height / FOLDS * 1.15


def test_a_group_cut_back_is_the_only_reason_a_message_is_left_out() -> None:
    filler = [(f"f{i}-{j}", f"cf{i}", "en", f"f{i}-{j}") for i in range(20) for j in range(3)]
    big = [("big1", "cbig", "en", "g"), ("big2", "cbig", "en", "g")]
    messages = pool_messages([*big, ("small", "csmall", "en", "g"), *filler])
    result = assigned(messages, tolerance=0.0)
    left_out = result.filter(pl.col("fold").is_null())
    assert set(left_out["left_out_reason"]) <= {"group_cut"}
    assert result.filter(pl.col("fold").is_not_null())["left_out_reason"].null_count() == (
        result["fold"].is_not_null().sum()
    )


def test_a_fold_that_gets_no_message_of_a_language_is_an_error() -> None:
    with pytest.raises(PartitionError, match=r"en/\d"):
        assigned(pool(channels=1))


def test_a_language_without_messages_in_the_pool_is_an_error() -> None:
    with pytest.raises(PartitionError, match=r"es/\d"):
        assigned(pool(), languages=("en", "es"))
