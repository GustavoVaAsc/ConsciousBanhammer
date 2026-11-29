import polars as pl

from banhammer.core.seeding import Seeder
from banhammer.pairing import PairSampler
from pairing_frames import rulesets_with_partitions

SEEDER = Seeder(7)


def partitioned_messages(
    count: int = 20, *, language: str = "en", partition: str = "test"
) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "message_id": [f"{partition}-{language}-{index}" for index in range(count)],
            "channel_id": [f"ch{index % 4}" for index in range(count)],
            "language": language,
            "dup_group_id": [f"{partition}-{language}-{index}" for index in range(count)],
            "partition": partition,
        }
    )


def sample(rulesets: pl.DataFrame, messages: pl.DataFrame, per_ruleset: int = 5) -> pl.DataFrame:
    return PairSampler(per_ruleset, SEEDER).sample(rulesets, messages)


def test_each_ruleset_gets_the_configured_number_of_distinct_messages() -> None:
    rulesets = rulesets_with_partitions([("a", "en", "test"), ("b", "en", "test")])
    pairs = sample(rulesets, partitioned_messages())
    counts = pairs.group_by("ruleset_id").agg(
        pl.len().alias("n"), pl.col("message_id").n_unique().alias("distinct")
    )
    assert counts["n"].to_list() == [5, 5]
    assert counts["distinct"].to_list() == [5, 5]


def test_messages_come_from_the_partition_and_language_of_the_ruleset() -> None:
    rulesets = rulesets_with_partitions([("a", "en", "test"), ("b", "es", "fold_1")])
    messages = pl.concat(
        [
            partitioned_messages(language="en", partition="test"),
            partitioned_messages(language="es", partition="test"),
            partitioned_messages(language="en", partition="fold_1"),
            partitioned_messages(language="es", partition="fold_1"),
        ]
    )
    pairs = sample(rulesets, messages)
    assert set(pairs.filter(pl.col("ruleset_id") == "a")["message_id"].str.slice(0, 7)) == {
        "test-en"
    }
    assert set(pairs.filter(pl.col("ruleset_id") == "b")["message_id"].str.slice(0, 9)) == {
        "fold_1-es"
    }
    assert pairs.filter(pl.col("ruleset_id") == "b")["partition"].unique().to_list() == ["fold_1"]
    assert pairs.filter(pl.col("ruleset_id") == "b")["language"].unique().to_list() == ["es"]


def test_a_ruleset_gets_at_most_one_message_of_each_duplicate_group() -> None:
    rulesets = rulesets_with_partitions([("a", "en", "test")])
    messages = partitioned_messages(12).with_columns(
        dup_group_id=pl.col("message_id")
        .str.extract(r"(\d+)$")
        .cast(pl.Int64)
        .mod(3)
        .cast(pl.String)
    )
    pairs = sample(rulesets, messages, per_ruleset=10)
    groups = pairs.join(messages.select("message_id", "dup_group_id"), on="message_id")
    assert groups["dup_group_id"].n_unique() == groups.height == 3


def test_a_small_pool_gives_every_available_message() -> None:
    rulesets = rulesets_with_partitions([("a", "en", "test")])
    pairs = sample(rulesets, partitioned_messages(3), per_ruleset=10)
    assert pairs.height == 3


def test_messages_left_out_of_every_partition_are_never_paired() -> None:
    rulesets = rulesets_with_partitions([("a", "en", "test")])
    messages = partitioned_messages(6).with_columns(
        partition=pl.when(pl.col("message_id").str.ends_with("0"))
        .then(None)
        .otherwise(pl.col("partition"))
    )
    pairs = sample(rulesets, messages, per_ruleset=10)
    assert "test-en-0" not in pairs["message_id"].to_list()
    assert pairs.height == 5


def test_a_pair_id_names_the_ruleset_and_the_message() -> None:
    rulesets = rulesets_with_partitions([("a", "en", "test")])
    pairs = sample(rulesets, partitioned_messages(2), per_ruleset=2)
    assert sorted(pairs["pair_id"].to_list()) == ["a|test-en-0", "a|test-en-1"]


def test_the_draw_is_repeatable_and_a_ruleset_draws_independently_of_the_others() -> None:
    both = rulesets_with_partitions([("a", "en", "test"), ("b", "en", "test")])
    alone = rulesets_with_partitions([("b", "en", "test")])
    messages = partitioned_messages(50)
    with_a = sample(both, messages).filter(pl.col("ruleset_id") == "b")
    without_a = sample(alone, messages)
    assert sorted(with_a["message_id"].to_list()) == sorted(without_a["message_id"].to_list())
    again = sample(both, messages)
    assert again.equals(sample(both, messages))


def test_two_rulesets_do_not_draw_the_same_messages() -> None:
    rulesets = rulesets_with_partitions([("a", "en", "test"), ("b", "en", "test")])
    pairs = sample(rulesets, partitioned_messages(200), per_ruleset=20)
    first = set(pairs.filter(pl.col("ruleset_id") == "a")["message_id"])
    second = set(pairs.filter(pl.col("ruleset_id") == "b")["message_id"])
    assert first != second
