import polars as pl

from banhammer.pairing import expand_roles
from pairing_frames import rulesets_with_folds

FOLDS = 5


def sampled(rows: list[tuple[str, str, int]]) -> pl.DataFrame:
    """Sampled pairs from `(ruleset_id, message_id, message_fold)` triples."""
    return pl.DataFrame(
        [
            {
                "pair_id": f"{ruleset_id}|{message_id}",
                "ruleset_id": ruleset_id,
                "message_id": message_id,
                "language": "en",
                "fold": fold,
            }
            for ruleset_id, message_id, fold in rows
        ],
        schema={
            "pair_id": pl.String,
            "ruleset_id": pl.String,
            "message_id": pl.String,
            "language": pl.String,
            "fold": pl.Int64,
        },
    )


RULESETS = rulesets_with_folds([("r1", "en", 1), ("r2", "en", 2)])


def rows_of(pairs: pl.DataFrame, ruleset: str, message: str) -> dict[tuple[int, str], bool]:
    own = pairs.filter((pl.col("ruleset_id") == ruleset) & (pl.col("message_id") == message))
    return {
        (fold, role): heldout
        for fold, role, heldout in own.select("fold", "role", "ruleset_heldout").iter_rows()
    }


def test_a_pair_is_tested_once_in_the_fold_of_its_message_and_trained_in_the_rest() -> None:
    pairs = expand_roles(sampled([("r1", "m", 3)]), RULESETS, FOLDS)
    rows = rows_of(pairs, "r1", "m")
    assert rows == {
        (3, "test"): False,
        (2, "train"): False,
        (4, "train"): False,
        (5, "train"): False,
    }


def test_a_held_out_ruleset_is_flagged_in_the_test_rows_of_its_own_fold_only() -> None:
    pairs = expand_roles(sampled([("r1", "in-1", 1), ("r1", "in-3", 3)]), RULESETS, FOLDS)
    assert rows_of(pairs, "r1", "in-1")[(1, "test")] is True
    assert rows_of(pairs, "r1", "in-3")[(3, "test")] is False
    assert not pairs.filter(pl.col("role") == "train")["ruleset_heldout"].any()


def test_a_pair_in_the_fold_of_its_ruleset_and_message_is_trained_in_every_other_fold() -> None:
    pairs = expand_roles(sampled([("r1", "m", 1)]), RULESETS, FOLDS)
    assert rows_of(pairs, "r1", "m") == {
        (1, "test"): True,
        (2, "train"): False,
        (3, "train"): False,
        (4, "train"): False,
        (5, "train"): False,
    }


def test_no_training_row_holds_a_message_of_its_fold_or_a_ruleset_held_out_in_it() -> None:
    rows = [
        (ruleset, f"m{fold}-{index}", fold)
        for ruleset in ("r1", "r2")
        for fold in range(1, 6)
        for index in range(2)
    ]
    pairs = expand_roles(sampled(rows), RULESETS, FOLDS)
    train = pairs.filter(pl.col("role") == "train")
    message_fold = sampled(rows).select("message_id", pl.col("fold").alias("message_fold"))
    ruleset_fold = RULESETS.select("ruleset_id", pl.col("fold").alias("ruleset_fold"))
    joined = train.join(message_fold, on="message_id").join(ruleset_fold, on="ruleset_id")
    assert (joined["fold"] != joined["message_fold"]).all()
    assert (joined["fold"] != joined["ruleset_fold"]).all()


def test_every_pair_is_tested_exactly_once() -> None:
    rows = [("r1", f"m{index}", index % 5 + 1) for index in range(10)]
    pairs = expand_roles(sampled(rows), RULESETS, FOLDS)
    tested = pairs.filter(pl.col("role") == "test").group_by("pair_id").len()
    assert tested.height == 10
    assert tested["len"].to_list() == [1] * 10


def test_a_fold_is_trained_on_the_seen_rulesets_and_tested_on_every_ruleset() -> None:
    rows = [(ruleset, f"{ruleset}-m{fold}", fold) for ruleset in ("r1", "r2") for fold in (1, 2)]
    pairs = expand_roles(sampled(rows), RULESETS, FOLDS)
    test_of_one = pairs.filter((pl.col("fold") == 1) & (pl.col("role") == "test"))
    assert set(test_of_one["ruleset_id"]) == {"r1", "r2"}
    train_of_one = pairs.filter((pl.col("fold") == 1) & (pl.col("role") == "train"))
    assert set(train_of_one["ruleset_id"]) == {"r2"}
    assert set(train_of_one["message_id"]) == {"r2-m2"}


def test_the_rows_are_ordered_by_fold_then_role_then_ruleset_and_message() -> None:
    rows = [("r2", "b", 2), ("r1", "a", 1), ("r1", "b", 2), ("r2", "a", 1)]
    pairs = expand_roles(sampled(rows), RULESETS, FOLDS)
    assert pairs.equals(pairs.sort("fold", "role", "ruleset_id", "message_id"))
    assert pairs.columns == [
        "pair_id",
        "ruleset_id",
        "message_id",
        "language",
        "fold",
        "role",
        "ruleset_heldout",
    ]
