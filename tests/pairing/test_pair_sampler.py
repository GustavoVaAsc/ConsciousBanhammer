import polars as pl
import pytest

from banhammer.core.seeding import Seeder
from banhammer.pairing import PairSampler, QuotaError
from pairing_frames import build_settings, rulesets_with_folds

SEEDER = Seeder(7)


def fold_messages(count: int = 20, *, language: str = "en", fold: int = 1) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "message_id": [f"f{fold}-{language}-{index}" for index in range(count)],
            "channel_id": [f"ch{fold}-{index % 4}" for index in range(count)],
            "language": language,
            "dup_group_id": [f"f{fold}-{language}-{index}" for index in range(count)],
            "fold": pl.Series([fold] * count, dtype=pl.Int64),
        }
    )


def sample(
    rulesets: pl.DataFrame, messages: pl.DataFrame, per_fold: int = 5, *, heldout: int | None = None
) -> pl.DataFrame:
    folds = max(2, int(messages["fold"].max()))  # type: ignore[arg-type]
    padding = [
        fold_messages(40, language=language, fold=fold).with_columns(
            pl.col("message_id") + "-pad", pl.col("dup_group_id") + "-pad"
        )
        for language in rulesets["language"].unique()
        for fold in range(1, folds + 1)
        if fold not in messages.filter(pl.col("language") == language)["fold"].to_list()
    ]
    messages = pl.concat([messages, *padding])
    heldout = per_fold if heldout is None else heldout
    plan = build_settings(
        outer_folds=folds,
        messages_per_ruleset=heldout + (folds - 1) * per_fold,
        heldout_messages_per_ruleset=heldout,
    )
    return PairSampler(plan, SEEDER).sample(rulesets, messages)


def test_each_ruleset_gets_the_configured_number_of_distinct_messages_in_every_fold() -> None:
    rulesets = rulesets_with_folds([("a", "en", 1), ("b", "en", 2)])
    messages = pl.concat([fold_messages(fold=1), fold_messages(fold=2), fold_messages(fold=3)])
    pairs = sample(rulesets, messages)
    counts = pairs.group_by("ruleset_id", "fold").agg(
        pl.len().alias("n"), pl.col("message_id").n_unique().alias("distinct")
    )
    assert counts.height == 6
    assert counts["n"].to_list() == [5] * 6
    assert counts["distinct"].to_list() == [5] * 6


def test_a_ruleset_is_paired_with_the_messages_of_every_fold_whatever_its_own() -> None:
    rulesets = rulesets_with_folds([("a", "en", 1)])
    messages = pl.concat([fold_messages(fold=1), fold_messages(fold=2)])
    pairs = sample(rulesets, messages)
    assert sorted(pairs["fold"].unique().to_list()) == [1, 2]
    assert pairs["message_id"].str.slice(0, 2).to_list().count("f2") == 5


def test_messages_come_from_the_language_of_the_ruleset() -> None:
    rulesets = rulesets_with_folds([("a", "en", 1), ("b", "es", 1)])
    messages = pl.concat([fold_messages(language="en"), fold_messages(language="es")])
    pairs = sample(rulesets, messages)
    assert set(pairs.filter(pl.col("ruleset_id") == "a")["message_id"].str.slice(3, 2)) == {"en"}
    assert set(pairs.filter(pl.col("ruleset_id") == "b")["message_id"].str.slice(3, 2)) == {"es"}
    assert pairs.filter(pl.col("ruleset_id") == "b")["language"].unique().to_list() == ["es"]


def in_first_fold(pairs: pl.DataFrame) -> pl.DataFrame:
    return pairs.filter(pl.col("fold") == 1)


def test_a_ruleset_gets_at_most_one_message_of_each_duplicate_group() -> None:
    rulesets = rulesets_with_folds([("a", "en", 1)])
    messages = fold_messages(12).with_columns(
        dup_group_id=pl.col("message_id")
        .str.extract(r"(\d+)$")
        .cast(pl.Int64)
        .mod(3)
        .cast(pl.String)
    )
    pairs = in_first_fold(sample(rulesets, messages, per_fold=3))
    groups = pairs.join(messages.select("message_id", "dup_group_id"), on="message_id")
    assert groups["dup_group_id"].n_unique() == groups.height == 3


def test_a_fold_with_fewer_duplicate_groups_than_the_quota_is_an_error() -> None:
    rulesets = rulesets_with_folds([("a", "en", 1)])
    with pytest.raises(QuotaError, match="fold 1"):
        sample(rulesets, fold_messages(3), per_fold=10)


def test_messages_left_out_of_every_fold_are_never_paired() -> None:
    rulesets = rulesets_with_folds([("a", "en", 1)])
    messages = fold_messages(6).with_columns(
        fold=pl.when(pl.col("message_id").str.ends_with("0")).then(None).otherwise(pl.col("fold"))
    )
    pairs = in_first_fold(sample(rulesets, messages, per_fold=5))
    assert "f1-en-0" not in pairs["message_id"].to_list()
    assert pairs.height == 5


def test_a_pair_id_names_the_ruleset_and_the_message() -> None:
    rulesets = rulesets_with_folds([("a", "en", 1)])
    pairs = in_first_fold(sample(rulesets, fold_messages(2), per_fold=2))
    assert sorted(pairs["pair_id"].to_list()) == ["a|f1-en-0", "a|f1-en-1"]
    assert pairs.columns == ["pair_id", "ruleset_id", "message_id", "language", "fold"]


def test_a_ruleset_draws_its_heldout_quota_in_its_own_fold_and_the_other_quota_elsewhere() -> None:
    rulesets = rulesets_with_folds([("a", "en", 2)])
    messages = pl.concat([fold_messages(fold=fold) for fold in (1, 2, 3)])
    pairs = sample(rulesets, messages, per_fold=3, heldout=8)
    assert dict(pairs.group_by("fold").len().iter_rows()) == {1: 3, 2: 8, 3: 3}


def test_the_draw_is_repeatable_and_a_ruleset_draws_independently_of_the_others() -> None:
    both = rulesets_with_folds([("a", "en", 1), ("b", "en", 2)])
    alone = rulesets_with_folds([("b", "en", 2)])
    messages = fold_messages(50)
    with_a = sample(both, messages).filter(pl.col("ruleset_id") == "b")
    without_a = sample(alone, messages)
    assert sorted(with_a["message_id"].to_list()) == sorted(without_a["message_id"].to_list())
    assert sample(both, messages).equals(sample(both, messages))


def test_two_rulesets_do_not_draw_the_same_messages() -> None:
    rulesets = rulesets_with_folds([("a", "en", 1), ("b", "en", 2)])
    pairs = sample(rulesets, fold_messages(200), per_fold=20)
    first = set(pairs.filter(pl.col("ruleset_id") == "a")["message_id"])
    second = set(pairs.filter(pl.col("ruleset_id") == "b")["message_id"])
    assert first != second
